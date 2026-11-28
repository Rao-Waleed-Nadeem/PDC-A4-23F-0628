#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    MIN_PROCS = 2,
    TAG_RING = 20
};

/*
 * Deadlock-freedom argument (non-blocking ring with Waitall):
 * MPI_Irecv and MPI_Isend are non-blocking: both return immediately without
 * waiting for a matching peer call. Every rank posts its receive from prev
 * and its send to next concurrently before waiting, so every send has a
 * matching posted receive on the target rank regardless of eager or
 * synchronous protocol. Neither send_val nor recv_val is read or modified
 * until MPI_Waitall completes both requests.
 */
static void ring_exchange_nonblocking(int rank, int size) {
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    int send_val = rank;
    int recv_val = -1;
    MPI_Request requests[2];

    /* Post non-blocking receive from prev into recv_val using TAG_RING. */
    MPI_CHECK(MPI_Irecv(&recv_val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, &requests[0]));
    /* Post non-blocking send of own rank to next using TAG_RING. */
    MPI_CHECK(MPI_Isend(&send_val, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD, &requests[1]));
    /* Complete both the non-blocking receive and send before reading recv_val. */
    MPI_CHECK(MPI_Waitall(2, requests, MPI_STATUSES_IGNORE));

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, send_val, next, recv_val, prev);
    fflush(stdout);
}

int main(int argc, char **argv) {
    /* Initialize the MPI execution environment. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed.\n");
        return EXIT_FAILURE;
    }

    /* Configure MPI_COMM_WORLD to return error codes for explicit MPI_CHECK handling. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    int rank = 0;
    int size = 0;
    /* Query this process's rank within MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* Query total number of processes to verify size >= 2. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size < MIN_PROCS) {
        if (rank == 0) {
            fprintf(stderr,
                    "Error: this program requires at least %d processes (got %d).\n",
                    MIN_PROCS, size);
            fflush(stderr);
        }
        /* Finalize MPI cleanly across all ranks before returning failure. */
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    ring_exchange_nonblocking(rank, size);

    /* Shut down the MPI execution environment cleanly after ring communication. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
