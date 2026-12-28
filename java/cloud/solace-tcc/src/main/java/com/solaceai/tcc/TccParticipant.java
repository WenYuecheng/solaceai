package com.solaceai.tcc;

public interface TccParticipant {
    boolean tryPrepare(BranchCommand command);
    boolean confirm(BranchCommand command);
    boolean cancel(BranchCommand command);
    String status(BranchCommand command);
}
