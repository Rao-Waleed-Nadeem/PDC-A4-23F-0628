#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    REQUIRED_PROCS = 4,
    INITIAL_VALUE = 42,
    MULTIPLIER = 2,
    ADDEND = 10,
    TAG_0_TO_1 = 10,
    TAG_1_TO_2 = 11,
    TAG_2_TO_3 = 12
};

/* Rank 0 role: initialize x = 42 and send it to rank 1 with TAG_0_TO_1. */
static void run_source(void) {
    int x = INITIAL_VALUE;
    /* Send initial integer x (42) from rank 0 to rank 1 using TAG_0_TO_1. */
    MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_0_TO_1, MPI_COMM_WORLD));
    printf("Process 0: initialized x = %d, sent %d to P1\n", x, x);
    fflush(stdout);
}

/* Relay role: receive from prev rank, apply linear transform, and forward to next rank. */
static void run_relay(int rank, int src_rank, int recv_tag,
                      int dst_rank, int send_tag, int factor, int offset) {
    int received = 0;
    /* Receive one integer from src_rank into received using exact recv_tag. */
    MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, src_rank, recv_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    int updated = received * factor + offset;
    /* Send transformed integer from current rank to dst_rank using exact send_tag. */
    MPI_CHECK(MPI_Send(&updated, 1, MPI_INT, dst_rank, send_tag, MPI_COMM_WORLD));
    printf("Process %d: received %d from P%d, sent %d to P%d\n",
           rank, received, src_rank, updated, dst_rank);
    fflush(stdout);
}

/* Rank 3 role: receive final integer from rank 2 and print it. */
static void run_sink(void) {
    int final_val = 0;
    /* Receive final integer from rank 2 into final_val using TAG_2_TO_3. */
    MPI_CHECK(MPI_Recv(&final_val, 1, MPI_INT, 2, TAG_2_TO_3, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    printf("Process 3: received %d from P2, final value = %d\n", final_val, final_val);
    fflush(stdout);
}

int main(int argc, char **argv) {
    /* Initialize the MPI execution environment. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed.\n");
        return EXIT_FAILURE;
    }

    /* Configure MPI_COMM_WORLD to return error codes for explicit handling via MPI_CHECK. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    int rank = 0;
    int size = 0;
    /* Query this process's rank within MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* Query total process count in MPI_COMM_WORLD to enforce size == 4. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size != REQUIRED_PROCS) {
        if (rank == 0) {
            fprintf(stderr,
                    "Error: this program requires exactly %d processes (got %d).\n",
                    REQUIRED_PROCS, size);
            fflush(stderr);
        }
        /* Finalize MPI cleanly across all ranks before exiting with failure. */
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        run_source();
    } else if (rank == 1) {
        run_relay(rank, 0, TAG_0_TO_1, 2, TAG_1_TO_2, MULTIPLIER, 0);
    } else if (rank == 2) {
        run_relay(rank, 1, TAG_1_TO_2, 3, TAG_2_TO_3, 1, ADDEND);
    } else {
        run_sink();
    }

    /* Shut down the MPI execution environment cleanly after all communication finishes. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
