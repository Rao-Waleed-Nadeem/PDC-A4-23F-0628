# Override make's built-in default CC (= cc) while preserving explicit overrides.
ifeq ($(origin CC),default)
CC = mpicc
endif

CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Werror -O2

MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := $(abspath $(MAKEFILE_DIR)/../../build)

# Each MPI task appends its target stem here.
PROGRAMS := q1a_message_chain q1b_ring_blocking q1b_ring_nonblocking q1c_all_to_all q2a_array_sum q2b_prime_counter q2c_matvec

.PHONY: all clean $(PROGRAMS)

all: $(PROGRAMS)

define PROGRAM_RULE
$(1): $(BUILD_DIR)/$(1)
endef
$(foreach prog,$(PROGRAMS),$(eval $(call PROGRAM_RULE,$(prog))))

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: %.c mpi_check.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
