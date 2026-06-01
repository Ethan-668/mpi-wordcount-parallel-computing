CXX      = g++
MPICXX   = mpic++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

SRCDIR = src
BINDIR = bin

COMMON_SRC = $(SRCDIR)/wordcount_common.cpp
COMMON_HDR = $(SRCDIR)/wordcount_common.h

.PHONY: all serial mpi hash openmp clean

all: serial mpi hash openmp

serial: $(BINDIR)/serial_wordcount

mpi: $(BINDIR)/mpi_wordcount

$(BINDIR)/serial_wordcount: $(SRCDIR)/serial_wordcount.cpp $(COMMON_SRC) $(COMMON_HDR)
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRCDIR)/serial_wordcount.cpp $(COMMON_SRC)

$(BINDIR)/mpi_wordcount: $(SRCDIR)/mpi_wordcount.cpp $(COMMON_SRC) $(COMMON_HDR)
	@mkdir -p $(BINDIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $(SRCDIR)/mpi_wordcount.cpp $(COMMON_SRC)

hash: $(BINDIR)/mpi_wordcount_hash

$(BINDIR)/mpi_wordcount_hash: $(SRCDIR)/mpi_wordcount_hash.cpp $(COMMON_SRC) $(COMMON_HDR)
	@mkdir -p $(BINDIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $(SRCDIR)/mpi_wordcount_hash.cpp $(COMMON_SRC)

openmp: $(BINDIR)/openmp_wordcount

$(BINDIR)/openmp_wordcount: $(SRCDIR)/openmp_wordcount.cpp $(COMMON_SRC) $(COMMON_HDR)
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $(SRCDIR)/openmp_wordcount.cpp $(COMMON_SRC)

clean:
	rm -rf $(BINDIR)
