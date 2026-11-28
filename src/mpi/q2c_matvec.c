#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    MATRIX_DIM = 8,
    ROOT_RANK = 0
};

/* Multiply num_rows rows (each of width MATRIX_DIM) by vector x into out. */
static void matvec_rows(const int *rows, const int *x, int *out, int num_rows) {
    for (int r = 0; r < num_rows; r++) {
        int sum = 0;
        for (int j = 0; j < MATRIX_DIM; j++) {
            sum += rows[r * MATRIX_DIM + j] * x[j];
        }
        out[r] = sum;
    }
}

/* Print a labeled integer vector of length n on one stdout line. */
static void print_vector(const char *label, const int *vec, int n) {
    printf("%s = [", label);
    for (int i = 0; i < n; i++) {
        printf("%s%d", (i > 0 ? ", " : ""), vec[i]);
    }
    printf("]\n");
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
    /* Query total process count to check M % p == 0 divisibility. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (MATRIX_DIM % size != 0) {
        if (rank == ROOT_RANK) {
            fprintf(stderr,
                    "Error: matrix dimension M (%d) must be divisible by process count p (%d).\n",
                    MATRIX_DIM, size);
            fflush(stderr);
        }
        /* Finalize MPI cleanly across all ranks when p does not divide M. */
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    int rows_per_proc = MATRIX_DIM / size;
    int x[MATRIX_DIM] = {0};
    int *A = NULL;
    int *y = NULL;

    if (rank == ROOT_RANK) {
        A = malloc((size_t)(MATRIX_DIM * MATRIX_DIM) * sizeof(int));
        y = malloc((size_t)MATRIX_DIM * sizeof(int));
        if (A == NULL || y == NULL) {
            free(A);
            free(y);
            fprintf(stderr, "Error: root failed to allocate matrix A or result vector y.\n");
            fflush(stderr);
            /* Abort all ranks if root heap allocation fails. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (int i = 0; i < MATRIX_DIM; i++) {
            x[i] = i + 1;
            for (int j = 0; j < MATRIX_DIM; j++) {
                A[i * MATRIX_DIM + j] = i + j;
            }
        }
    }

    int *local_A = malloc((size_t)(rows_per_proc * MATRIX_DIM) * sizeof(int));
    int *local_y = malloc((size_t)rows_per_proc * sizeof(int));
    if (local_A == NULL || local_y == NULL) {
        free(local_A);
        free(local_y);
        free(A);
        free(y);
        fprintf(stderr, "Error: rank %d failed to allocate local matrix/vector buffers.\n", rank);
        fflush(stderr);
        /* Abort all ranks if local buffer allocation fails. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Broadcast the full M-element vector x from root (rank 0) to every process. */
    MPI_CHECK(MPI_Bcast(x, MATRIX_DIM, MPI_INT, ROOT_RANK, MPI_COMM_WORLD));

    /* Scatter equal row blocks of (M/p)*M ints from matrix A at root (rank 0) to all ranks. */
    MPI_CHECK(MPI_Scatter(A, rows_per_proc * MATRIX_DIM, MPI_INT,
                          local_A, rows_per_proc * MATRIX_DIM, MPI_INT,
                          ROOT_RANK, MPI_COMM_WORLD));

    matvec_rows(local_A, x, local_y, rows_per_proc);

    /* Gather each rank's M/p result elements into y at root (rank 0). */
    MPI_CHECK(MPI_Gather(local_y, rows_per_proc, MPI_INT,
                         y, rows_per_proc, MPI_INT,
                         ROOT_RANK, MPI_COMM_WORLD));

    int exit_code = EXIT_SUCCESS;
    if (rank == ROOT_RANK) {
        int y_serial[MATRIX_DIM] = {0};
        matvec_rows(A, x, y_serial, MATRIX_DIM);

        int match = 1;
        for (int i = 0; i < MATRIX_DIM; i++) {
            if (y[i] != y_serial[i]) {
                match = 0;
                break;
            }
        }

        printf("Processes: %d, rows per process: %d\n", size, rows_per_proc);
        print_vector("y", y, MATRIX_DIM);
        print_vector("serial y", y_serial, MATRIX_DIM);
        printf("Verification: %s\n", match ? "PASS" : "FAIL");
        fflush(stdout);
        if (!match) {
            exit_code = EXIT_FAILURE;
        }
    }

    free(local_A);
    free(local_y);
    free(A);
    free(y);

    /* Shut down the MPI execution environment cleanly after matrix-vector verification. */
    MPI_CHECK(MPI_Finalize());
    return exit_code;
}
