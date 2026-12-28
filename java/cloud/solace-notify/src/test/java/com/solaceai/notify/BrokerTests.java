package com.solaceai.notify;
import com.rabbitmq.client.*;
import com.solaceai.notify.Contracts.*;
import tools.jackson.databind.json.JsonMapper;
import org.junit.jupiter.api.Test;
import java.io.IOException;
import java.util.List;
import static org.assertj.core.api.Assertions.*;
import static org.mockito.Mockito.*;

class BrokerTests {
    final CareClient care=mock(CareClient.class);
    final NotifyStore store=mock(NotifyStore.class);
    final Channel channel=mock(Channel.class);
    final JsonMapper json=JsonMapper.builder().build();
    final Broker broker=new Broker(care,store,json,"127.0.0.1",5672,"guest","guest","test");
    final Event event=new Event("school","event","CARE_RISK_REGISTERED",1);
    final Claim claim=new Claim(true,event,new Receipt("event","owner",1));

    @Test void returnedAndNegativeConfirmNeverConfirmCare() throws Exception {
        doAnswer(call->{
            ReturnListener listener=call.getArgument(0);
            listener.handleReturn(312,"NO_ROUTE","","test",null,new byte[0]);
            return null;
        }).when(channel).addReturnListener(any(ReturnListener.class));
        assertThatThrownBy(()->broker.publishClaim(channel,claim)).isInstanceOf(IllegalStateException.class);
        verify(care,never()).confirm(any());
        var captured=org.mockito.ArgumentCaptor.forClass(ReturnListener.class);
        verify(channel).addReturnListener(captured.capture());
        verify(channel).removeReturnListener(captured.getValue());
        reset(channel);
        doThrow(new IOException("negative confirm")).when(channel).waitForConfirmsOrDie(5000);
        assertThatThrownBy(()->broker.publishClaim(channel,claim)).isInstanceOf(IOException.class);
        verify(care,never()).confirm(any());
    }
    @Test void ackOnlyAfterDurableAcceptance() throws Exception {
        var props=new AMQP.BasicProperties.Builder().build();
        when(channel.basicGet("test",false)).thenReturn(new GetResponse(new Envelope(42,false,"","test"),props,json.writeValueAsBytes(event),0));
        var risk=new Risk("school","event",List.of("member"));
        when(care.risk(event)).thenReturn(risk);
        broker.consume(channel);
        var order=inOrder(care,store,channel);
        order.verify(care).risk(event);
        order.verify(store).accept(event,risk);
        order.verify(channel).basicAck(42,false);
    }
    @Test void storeFailureAndFailedRetryPublishLeaveMessageUnacked() throws Exception {
        var props=new AMQP.BasicProperties.Builder().build();
        when(channel.basicGet("test",false)).thenReturn(new GetResponse(new Envelope(42,false,"","test"),props,json.writeValueAsBytes(event),0));
        var risk=new Risk("school","event",List.of("member"));
        when(care.risk(event)).thenReturn(risk);
        doThrow(new IllegalStateException()).when(store).accept(event,risk);
        doThrow(new IOException("disconnected")).when(channel).waitForConfirmsOrDie(5000);
        assertThatThrownBy(()->broker.consume(channel)).isInstanceOf(IOException.class);
        verify(channel,never()).basicAck(anyLong(),anyBoolean());
    }

    @Test void attemptHeaderIsBoundedAndMalformedValuesDefaultToZero() {
        assertThat(Broker.attempt(-1)).isZero();
        assertThat(Broker.attempt(1000)).isEqualTo(2);
        assertThat(Broker.attempt(1)).isEqualTo(1);
        assertThat(Broker.attempt("bad")).isZero();
    }
    @Test void duplicateAcknowledgedWithoutCareLookup() throws Exception {
        var props=new AMQP.BasicProperties.Builder().build();
        when(channel.basicGet("test",false)).thenReturn(new GetResponse(new Envelope(42,true,"","test"),props,json.writeValueAsBytes(event),0));
        when(store.hasEvent(event)).thenReturn(true);
        broker.consume(channel);
        verify(channel).basicAck(42,false);
        verify(care,never()).risk(any());
        verify(store,never()).dead(any(),anyString());
    }
}
