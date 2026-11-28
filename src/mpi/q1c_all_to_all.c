#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    VALUE_STRIDE = 10,
    TAG_ALL_TO_ALL = 30
};

/*
 * Deadlock-free strategy (global lexicographic pair ordering):
 * For peer = 0 .. size - 1 (skipping self):
 *   - If rank < peer: send local_data[peer] to peer, then receive recv_buf[peer] from peer.
 *   - If rank > peer: receive recv_buf[peer] from peer, then send local_data[peer] to peer.
 *
 * Argument: Every rank visits its unordered pairs {min, max} in the exact same
 * global lexicographic order. Therefore the smallest unfinished pair {a, b} (a < b)
 * always has both rank a and rank b waiting on that same pair, executing
 * complementary calls (lower sends first, higher receives first). Progress is
 * guaranteed even under synchronous sends (PDC_SSEND=1) without relying on
 * eager buffering.
 */
static void exchange_all_to_all(int rank, int size, const int *local_data, int *recv_buf) {
    /* Self element (j == rank) is populated by local assignment without MPI communication. */
    recv_buf[rank] = local_data[rank];

    for (int peer = 0; peer < size; peer++) {
        if (peer == rank) {
            continue;
        }
        if (rank < peer) {
            /* Lower rank sends local_data[peer] to peer first using TAG_ALL_TO_ALL. */
            MPI_CHECK(MPI_Send(&local_data[peer], 1, MPI_INT, peer, TAG_ALL_TO_ALL, MPI_COMM_WORLD));
            /* Lower rank then receives peer's element into recv_buf[peer] from peer. */
            MPI_CHECK(MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, TAG_ALL_TO_ALL, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        } else {
            /* Higher rank receives peer's element into recv_buf[peer] from peer first. */
            MPI_CHECK(MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, TAG_ALL_TO_ALL, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            /* Higher rank then sends local_data[peer] to peer using TAG_ALL_TO_ALL. */
            MPI_CHECK(MPI_Send(&local_data[peer], 1, MPI_INT, peer, TAG_ALL_TO_ALL, MPI_COMM_WORLD));
        }
    }
}

static void print_recv_buffer(int rank, int size, const int *recv_buf) {
    size_t cap = 64 + (size_t)size * 16;
    char *line = malloc(cap);
    if (line == NULL) {
        fprintf(stderr, "Error: rank %d failed to allocate output line buffer.\n", rank);
        fflush(stderr);
        /* Abort all ranks if output buffer allocation fails on a single rank. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int written = snprintf(line, cap, "Process %d: recv_buf = [", rank);
    if (written < 0 || (size_t)written >= cap) {
        free(line);
        fprintf(stderr, "Error: rank %d output formatting overflow.\n", rank);
        fflush(stderr);
        /* Abort on unexpected formatting error. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    size_t pos = (size_t)written;
    for (int j = 0; j < size; j++) {
        int step = snprintf(line + pos, cap - pos, "%s%d", (j > 0 ? ", " : ""), recv_buf[j]);
        if (step < 0 || pos + (size_t)step >= cap) {
            free(line);
            fprintf(stderr, "Error: rank %d output formatting truncated.\n", rank);
            fflush(stderr);
            /* Abort on unexpected formatting error. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        pos += (size_t)step;
    }

    int end = snprintf(line + pos, cap - pos, "]\n");
    if (end < 0 || pos + (size_t)end >= cap) {
        free(line);
        fprintf(stderr, "Error: rank %d output formatting overflow at closing bracket.\n", rank);
        fflush(stderr);
        /* Abort on unexpected formatting error. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    fputs(line, stdout);
    fflush(stdout);
    free(line);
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
    /* Query total number of processes in MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int *local_data = malloc((size_t)size * sizeof(int));
    int *recv_buf = malloc((size_t)size * sizeof(int));
    if (local_data == NULL || recv_buf == NULL) {
        free(local_data);
        free(recv_buf);
        fprintf(stderr, "Error: rank %d failed to allocate arrays for size %d.\n", rank, size);
        fflush(stderr);
        /* Abort all ranks cleanly if heap allocation fails on any rank. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (int i = 0; i < size; i++) {
        local_data[i] = rank * VALUE_STRIDE + i;
        recv_buf[i] = -1;
    }

    exchange_all_to_all(rank, size, local_data, recv_buf);
    print_recv_buffer(rank, size, recv_buf);

    free(local_data);
    free(recv_buf);

    /* Shut down the MPI execution environment cleanly after all exchanges complete. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
