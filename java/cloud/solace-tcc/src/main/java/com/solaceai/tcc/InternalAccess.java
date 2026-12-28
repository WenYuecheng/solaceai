package com.solaceai.tcc;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;

public final class InternalAccess {
    public static final String SECRET_HEADER = "X-Solace-Internal-Secret";
    public static final String XID_HEADER = "X-Solace-Xid";
    public static final String BRANCH_HEADER = "X-Solace-BranchId";
    private InternalAccess() {}
    public static boolean authorized(String expected, String supplied) {
        return expected != null && !expected.isBlank() && supplied != null &&
                MessageDigest.isEqual(expected.getBytes(StandardCharsets.UTF_8), supplied.getBytes(StandardCharsets.UTF_8));
    }
}
