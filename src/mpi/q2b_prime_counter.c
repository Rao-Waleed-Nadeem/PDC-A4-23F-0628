#include <ctype.h>
#include <errno.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "mpi_check.h"

enum {
    ROOT_RANK = 0,
    MAX_BOUND = 2147483646
};

/* Parse a strict non-negative integer <= MAX_BOUND without leading/trailing junk. */
static int parse_bound(const char *arg, long long *out) {
    if (arg == NULL || arg[0] == '\0' || !isdigit((unsigned char)arg[0])) {
        return 0;
    }
    errno = 0;
    char *endptr = NULL;
    long long val = strtoll(arg, &endptr, 10);
    if (errno == ERANGE || endptr == arg || *endptr != '\0') {
        return 0;
    }
    if (val < 0 || val > MAX_BOUND) {
        return 0;
    }
    *out = val;
    return 1;
}

/* Compute the inclusive [lo, hi] sub-range assigned to rank out of size processes. */
static void compute_subrange(long long a, long long b, int rank, int size,
                             long long *lo_out, long long *hi_out) {
    long long total_len = b - a + 1LL;
    long long chunk = (total_len + (long long)size - 1LL) / (long long)size;
    long long lo = a + (long long)rank * chunk;
    long long raw_hi = a + ((long long)rank + 1LL) * chunk - 1LL;
    *lo_out = lo;
    *hi_out = (raw_hi < b) ? raw_hi : b;
}

/* Return 1 if n is prime, 0 otherwise. */
static int is_prime(long long n) {
    if (n < 2) {
        return 0;
    }
    if (n == 2) {
        return 1;
    }
    if (n % 2 == 0) {
        return 0;
    }
    for (long long d = 3; d <= n / d; d += 2) {
        if (n % d == 0) {
            return 0;
        }
    }
    return 1;
}

/* Count primes in the inclusive interval [lo, hi]; returns 0 when lo > hi. */
static int count_primes_in_range(long long lo, long long hi) {
    int count = 0;
    for (long long n = lo; n <= hi; n++) {
        if (is_prime(n)) {
            count++;
        }
    }
    return count;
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
    /* Query total process count to split [a, b] across p processes. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int bounds[2] = {0, 0};
    if (rank == ROOT_RANK) {
        long long a = 0;
        long long b = 0;
        if (argc != 3 || !parse_bound(argv[1], &a) || !parse_bound(argv[2], &b) || a > b) {
            fprintf(stderr,
                    "Usage: %s <a> <b> (with 0 <= a <= b <= %d)\n",
                    (argc > 0 && argv[0] != NULL) ? argv[0] : "q2b_prime_counter",
                    MAX_BOUND);
            fflush(stderr);
            /* Abort all ranks cleanly when root detects invalid command-line arguments. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        bounds[0] = (int)a;
        bounds[1] = (int)b;
    }

    /* Broadcast packed [a, b] bounds from root (rank 0) to all ranks in one collective call. */
    MPI_CHECK(MPI_Bcast(bounds, 2, MPI_INT, ROOT_RANK, MPI_COMM_WORLD));

    long long a = (long long)bounds[0];
    long long b = (long long)bounds[1];
    long long lo = 0;
    long long hi = -1;
    compute_subrange(a, b, rank, size, &lo, &hi);
    int local_count = count_primes_in_range(lo, hi);

    int *counts = NULL;
    if (rank == ROOT_RANK) {
        counts = malloc((size_t)size * sizeof(int));
        if (counts == NULL) {
            fprintf(stderr, "Error: root failed to allocate counts array for %d ranks.\n", size);
            fflush(stderr);
            /* Abort all ranks if root gather buffer allocation fails. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* Gather each rank's local prime count into counts[0..size-1] on root (rank 0). */
    MPI_CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, ROOT_RANK, MPI_COMM_WORLD));

    if (rank == ROOT_RANK) {
        long long total = 0;
        for (int r = 0; r < size; r++) {
            long long r_lo = 0;
            long long r_hi = -1;
            compute_subrange(a, b, r, size, &r_lo, &r_hi);
            if (r_lo > r_hi) {
                printf("Process %d: range empty, local prime count = %d\n", r, counts[r]);
            } else {
                printf("Process %d: range [%lld, %lld], local prime count = %d\n",
                       r, r_lo, r_hi, counts[r]);
            }
            total += (long long)counts[r];
        }
        printf("Total primes between %lld and %lld: %lld\n", a, b, total);
        fflush(stdout);
        free(counts);
    }

    /* Shut down the MPI execution environment cleanly after root prints results. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
