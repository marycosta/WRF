# libwrfgpu.a -- HIP kernels for WRF (built from the top-level Makefile when HIPCC is set)
include ../configure.wrf

HIPCC    ?= hipcc
HIPFLAGS ?= --offload-arch=gfx90a -O3 -ffp-contract=off -fPIC -std=c++17
SRCS     := $(wildcard *.hip)
OBJS     := $(SRCS:.hip=.o)

libwrfgpu.a: $(OBJS)
	$(AR) $(ARFLAGS) $@ $(OBJS)
	$(RANLIB) $@

%.o: %.hip wrf_gpu.h wrf_gpu_protos.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

clean:
	rm -f *.o libwrfgpu.a

.PHONY: clean
