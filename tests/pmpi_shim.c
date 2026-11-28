#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int env_flag(const char *name) {
    const char *val = getenv(name);
    return (val != NULL && val[0] != '\0' && strcmp(val, "0") != 0);
}

static void format_int_value(const void *buf, int count, MPI_Datatype datatype,
                             char *out, size_t out_sz) {
    if (datatype == MPI_INT && buf != NULL && buf != MPI_IN_PLACE && count > 0) {
        snprintf(out, out_sz, "%d", *(const int *)buf);
    } else {
        snprintf(out, out_sz, "-");
    }
}

static void emit_trace(int rank, const char *op, const char *peer,
                       const char *root, const char *tag, int count,
                       const char *value) {
    if (!env_flag("PDC_TRACE")) {
        return;
    }
    char line[256];
    int n = snprintf(line, sizeof(line),
                     "PMPI|rank=%d|op=%s|peer=%s|root=%s|tag=%s|count=%d|value=%s\n",
                     rank, op, peer, root, tag, count, value);
    if (n > 0) {
        line[sizeof(line) - 1] = '\0';
        fputs(line, stderr);
        fflush(stderr);
    }
}

int MPI_Send(const void *buf, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm) {
    int rc;
    if (env_flag("PDC_SSEND")) {
        rc = PMPI_Ssend(buf, count, datatype, dest, tag, comm);
    } else {
        rc = PMPI_Send(buf, count, datatype, dest, tag, comm);
    }
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        char peer_str[32];
        char tag_str[32];
        char val_str[32];
        PMPI_Comm_rank(comm, &rank);
        snprintf(peer_str, sizeof(peer_str), "%d", dest);
        snprintf(tag_str, sizeof(tag_str), "%d", tag);
        format_int_value(buf, count, datatype, val_str, sizeof(val_str));
        emit_trace(rank, "SEND", peer_str, "-", tag_str, count, val_str);
    }
    return rc;
}

int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status *status) {
    MPI_Status local_status;
    MPI_Status *eff_status = (status == MPI_STATUS_IGNORE) ? &local_status : status;
    int rc = PMPI_Recv(buf, count, datatype, source, tag, comm, eff_status);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        int eff_source = (rc == MPI_SUCCESS) ? eff_status->MPI_SOURCE : source;
        int eff_tag = (rc == MPI_SUCCESS) ? eff_status->MPI_TAG : tag;
        char peer_str[32];
        char tag_str[32];
        char val_str[32];
        PMPI_Comm_rank(comm, &rank);
        snprintf(peer_str, sizeof(peer_str), "%d", eff_source);
        snprintf(tag_str, sizeof(tag_str), "%d", eff_tag);
        if (rc == MPI_SUCCESS) {
            format_int_value(buf, count, datatype, val_str, sizeof(val_str));
        } else {
            snprintf(val_str, sizeof(val_str), "-");
        }
        emit_trace(rank, "RECV", peer_str, "-", tag_str, count, val_str);
    }
    return rc;
}

int MPI_Isend(const void *buf, int count, MPI_Datatype datatype, int dest,
              int tag, MPI_Comm comm, MPI_Request *request) {
    char val_str[32];
    int trace = env_flag("PDC_TRACE");
    if (trace) {
        format_int_value(buf, count, datatype, val_str, sizeof(val_str));
    }
    int rc;
    if (env_flag("PDC_SSEND")) {
        rc = PMPI_Issend(buf, count, datatype, dest, tag, comm, request);
    } else {
        rc = PMPI_Isend(buf, count, datatype, dest, tag, comm, request);
    }
    if (trace) {
        int rank = -1;
        char peer_str[32];
        char tag_str[32];
        PMPI_Comm_rank(comm, &rank);
        snprintf(peer_str, sizeof(peer_str), "%d", dest);
        snprintf(tag_str, sizeof(tag_str), "%d", tag);
        emit_trace(rank, "ISEND", peer_str, "-", tag_str, count, val_str);
    }
    return rc;
}

int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request *request) {
    int rc = PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        char peer_str[32];
        char tag_str[32];
        PMPI_Comm_rank(comm, &rank);
        snprintf(peer_str, sizeof(peer_str), "%d", source);
        snprintf(tag_str, sizeof(tag_str), "%d", tag);
        emit_trace(rank, "IRECV", peer_str, "-", tag_str, count, "-");
    }
    return rc;
}

int MPI_Waitall(int count, MPI_Request array_of_requests[],
                MPI_Status array_of_statuses[]) {
    int rc = PMPI_Waitall(count, array_of_requests, array_of_statuses);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
        emit_trace(rank, "WAITALL", "-", "-", "-", count, "-");
    }
    return rc;
}

int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
              MPI_Comm comm) {
    int rc = PMPI_Bcast(buffer, count, datatype, root, comm);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        char root_str[32];
        char val_str[32];
        PMPI_Comm_rank(comm, &rank);
        snprintf(root_str, sizeof(root_str), "%d", root);
        if (rc == MPI_SUCCESS) {
            format_int_value(buffer, count, datatype, val_str, sizeof(val_str));
        } else {
            snprintf(val_str, sizeof(val_str), "-");
        }
        emit_trace(rank, "BCAST", "-", root_str, "-", count, val_str);
    }
    return rc;
}

int MPI_Scatter(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
                MPI_Comm comm) {
    int rc = PMPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                          recvtype, root, comm);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        char root_str[32];
        char val_str[32];
        PMPI_Comm_rank(comm, &rank);
        int in_place = (rank == root && recvbuf == MPI_IN_PLACE);
        int eff_count = in_place ? sendcount : recvcount;
        MPI_Datatype eff_type = in_place ? sendtype : recvtype;
        const void *eff_buf = in_place ? sendbuf : recvbuf;
        snprintf(root_str, sizeof(root_str), "%d", root);
        if (rc == MPI_SUCCESS) {
            format_int_value(eff_buf, eff_count, eff_type, val_str, sizeof(val_str));
        } else {
            snprintf(val_str, sizeof(val_str), "-");
        }
        emit_trace(rank, "SCATTER", "-", root_str, "-", eff_count, val_str);
    }
    return rc;
}

int MPI_Gather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
               void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
               MPI_Comm comm) {
    int rc = PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                         recvtype, root, comm);
    if (env_flag("PDC_TRACE")) {
        int rank = -1;
        char root_str[32];
        char val_str[32];
        PMPI_Comm_rank(comm, &rank);
        int in_place = (rank == root && sendbuf == MPI_IN_PLACE);
        int eff_count = in_place ? recvcount : sendcount;
        MPI_Datatype eff_type = in_place ? recvtype : sendtype;
        const void *eff_buf = in_place ? recvbuf : sendbuf;
        snprintf(root_str, sizeof(root_str), "%d", root);
        if (rc == MPI_SUCCESS) {
            format_int_value(eff_buf, eff_count, eff_type, val_str, sizeof(val_str));
        } else {
            snprintf(val_str, sizeof(val_str), "-");
        }
        emit_trace(rank, "GATHER", "-", root_str, "-", eff_count, val_str);
    }
    return rc;
}

int MPI_Reduce(const void *sendbuf, void *recvbuf, int count,
               MPI_Datatype datatype, MPI_Op op, int root, MPI_Comm comm) {
    int rank = -1;
    PMPI_Comm_rank(comm, &rank);
    int rc = PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
    if (rc == MPI_SUCCESS && env_flag("PDC_CORRUPT_REDUCE") && rank == root &&
        datatype == MPI_LONG_LONG && recvbuf != NULL && count > 0) {
        ((long long *)recvbuf)[0] += 1LL;
    }
    if (env_flag("PDC_TRACE")) {
        char root_str[32];
        char val_str[32];
        snprintf(root_str, sizeof(root_str), "%d", root);
        if (rc == MPI_SUCCESS && rank == root) {
            format_int_value(recvbuf, count, datatype, val_str, sizeof(val_str));
        } else {
            format_int_value(sendbuf, count, datatype, val_str, sizeof(val_str));
        }
        emit_trace(rank, "REDUCE", "-", root_str, "-", count, val_str);
    }
    return rc;
}
