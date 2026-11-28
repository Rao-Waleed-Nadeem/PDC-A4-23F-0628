#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    TOTAL_ELEMENTS = 1000000,
    ROOT_RANK = 0
};

/* Compute the sum of a local integer chunk using 64-bit accumulation. */
static long long sum_chunk(const int *local_arr, int count) {
    long long sum = 0;
    for (int i = 0; i < count; i++) {
        sum += (long long)local_arr[i];
    }
    return sum;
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
    /* Query total process count to check equal chunk divisibility. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (TOTAL_ELEMENTS % size != 0) {
        if (rank == ROOT_RANK) {
            fprintf(stderr,
                    "Error: N (%d) must be evenly divisible by process count p (%d).\n",
                    TOTAL_ELEMENTS, size);
            fflush(stderr);
        }
        /* Finalize MPI cleanly across all ranks when p does not divide N. */
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    int chunk = TOTAL_ELEMENTS / size;
    int *full_arr = NULL;
    if (rank == ROOT_RANK) {
        full_arr = malloc((size_t)TOTAL_ELEMENTS * sizeof(int));
        if (full_arr == NULL) {
            fprintf(stderr, "Error: root failed to allocate array of %d ints.\n", TOTAL_ELEMENTS);
            fflush(stderr);
            /* Abort all ranks if root array allocation fails. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (int i = 0; i < TOTAL_ELEMENTS; i++) {
            full_arr[i] = i + 1;
        }
    }

    int *local_arr = malloc((size_t)chunk * sizeof(int));
    if (local_arr == NULL) {
        free(full_arr);
        fprintf(stderr, "Error: rank %d failed to allocate chunk of %d ints.\n", rank, chunk);
        fflush(stderr);
        /* Abort all ranks if local receive buffer allocation fails. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Synchronize all ranks before starting the root's parallel-section timer. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* Record start wall time; root uses this to time Scatter + local sum + Reduce. */
    double t0 = MPI_Wtime();

    /* Distribute equal chunks of chunk ints from root (rank 0) to every rank. */
    MPI_CHECK(MPI_Scatter(full_arr, chunk, MPI_INT, local_arr, chunk, MPI_INT, ROOT_RANK, MPI_COMM_WORLD));

    long long local_sum = sum_chunk(local_arr, chunk);
    long long global_sum = 0;
    /* Sum each rank's 64-bit local_sum into global_sum at root (rank 0). */
    MPI_CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, ROOT_RANK, MPI_COMM_WORLD));

    /* Record end wall time immediately after Reduce; elapsed time is the root's measurement. */
    double t1 = MPI_Wtime();

    int exit_code = EXIT_SUCCESS;
    if (rank == ROOT_RANK) {
        double elapsed = t1 - t0;
        long long expected = (long long)TOTAL_ELEMENTS * ((long long)TOTAL_ELEMENTS + 1) / 2;
        int ok = (global_sum == expected);
        printf("Processes: %d\n", size);
        printf("Elements per process: %d\n", chunk);
        printf("Global sum: %lld\n", global_sum);
        printf("Expected sum: %lld\n", expected);
        printf("Verification: %s\n", ok ? "PASS" : "FAIL");
        printf("Elapsed time: %.6f seconds\n", elapsed);
        fflush(stdout);
        if (!ok) {
            exit_code = EXIT_FAILURE;
        }
    }

    free(local_arr);
    free(full_arr);

    /* Shut down the MPI execution environment cleanly after verification. */
    MPI_CHECK(MPI_Finalize());
    return exit_code;
}
