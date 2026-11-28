#ifndef MPI_CHECK_H
#define MPI_CHECK_H

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Check an MPI call after MPI_ERRORS_RETURN is enabled; abort cleanly on failure. */
#define MPI_CHECK(call)                                                       \
    do {                                                                      \
        int mpi_err__ = (call);                                               \
        if (mpi_err__ != MPI_SUCCESS) {                                       \
            char mpi_err_str__[MPI_MAX_ERROR_STRING] = "unknown MPI error";   \
            int mpi_err_len__ = 0;                                            \
            MPI_Error_string(mpi_err__, mpi_err_str__, &mpi_err_len__);       \
            fprintf(stderr, "MPI error at %s:%d (%s): %s\n",                  \
                    __FILE__, __LINE__, #call, mpi_err_str__);                \
            fflush(stderr);                                                   \
            MPI_Abort(MPI_COMM_WORLD, mpi_err__);                             \
        }                                                                     \
    } while (0)

#endif /* MPI_CHECK_H */
