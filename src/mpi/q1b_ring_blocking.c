#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    MIN_PROCS = 2,
    TAG_RING = 20
};

/*
 * Deadlock-freedom argument (parity ordering for blocking Send/Recv):
 * If every rank calls MPI_Send before MPI_Recv, a synchronous send (or large
 * message) waits indefinitely for a matching receive that is never posted,
 * creating a circular wait around the ring.
 *
 * By making even ranks send first and odd ranks receive first:
 *   - Every odd rank immediately posts MPI_Recv from its even predecessor,
 *     so all even-to-odd sends complete and unblock the even ranks to post
 *     their MPI_Recv calls.
 *   - For odd p, both rank p-1 and rank 0 are even: rank 1 (odd) posts
 *     MPI_Recv from rank 0, which lets rank 0 complete its send to rank 1
 *     and immediately post MPI_Recv from rank p-1, breaking the cycle.
 */
static void ring_exchange_blocking(int rank, int size) {
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    int send_val = rank;
    int recv_val = -1;

    if (rank % 2 == 0) {
        /* Even rank: send own rank to next neighbor first using TAG_RING. */
        MPI_CHECK(MPI_Send(&send_val, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
        /* Even rank: then receive neighbor's rank from prev using TAG_RING. */
        MPI_CHECK(MPI_Recv(&recv_val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    } else {
        /* Odd rank: receive neighbor's rank from prev first using TAG_RING. */
        MPI_CHECK(MPI_Recv(&recv_val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        /* Odd rank: then send own rank to next neighbor using TAG_RING. */
        MPI_CHECK(MPI_Send(&send_val, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
    }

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

    ring_exchange_blocking(rank, size);

    /* Shut down the MPI execution environment cleanly after ring communication. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
