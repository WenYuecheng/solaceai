package com.solaceai.identity;

/** Delivery boundary. No transport is configured by default. */
public interface CodeDelivery {
    boolean available();
    void deliver(String email, String code);
}
