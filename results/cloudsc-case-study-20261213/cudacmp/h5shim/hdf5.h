/*
 * Minimal stand-in for the five HDF5 calls the CloudSC dwarf's load_state.cu makes, so the CUDA variants build
 * without an HDF5 installation. H5Fopen("input.h5") reads the directory "input.h5.d" made by convert_h5.py, one
 * raw file per dataset: int32 type (0 float64, 1 int64, 2 int32, 3 bool), int64 count, then the values.
 */
#ifndef H5SHIM_HDF5_H
#define H5SHIM_HDF5_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef long long hid_t;
typedef int herr_t;

#define H5F_ACC_RDONLY 0
#define H5P_DEFAULT 0
#define H5S_ALL 0
#define H5T_NATIVE_DOUBLE 1
#define H5T_NATIVE_INT 2

static char h5shim_dirs[64][512];
static int h5shim_ndirs = 0;
static FILE *h5shim_open[64];
static int h5shim_nopen = 0;

static hid_t H5Fopen(const char *name, unsigned flags, hid_t fapl) {
  (void)flags; (void)fapl;
  int id = h5shim_ndirs++ % 64;
  snprintf(h5shim_dirs[id], sizeof h5shim_dirs[id], "%s.d", name);
  return id;
}

static herr_t H5Fclose(hid_t file) { (void)file; return 0; }

static hid_t H5Dopen2(hid_t file, const char *name, hid_t dapl) {
  (void)dapl;
  char path[1024];
  while (*name == '/') name++;
  snprintf(path, sizeof path, "%s/%s.bin", h5shim_dirs[file], name);
  FILE *fp = fopen(path, "rb");
  if (!fp) { fprintf(stderr, "h5shim: cannot open %s\n", path); exit(1); }
  int id = h5shim_nopen++ % 64;
  h5shim_open[id] = fp;
  return id;
}

static herr_t H5Dread(hid_t dset, hid_t memtype, hid_t ms, hid_t fs, hid_t xfer, void *buf) {
  (void)ms; (void)fs; (void)xfer;
  FILE *fp = h5shim_open[dset];
  int32_t type = -1;
  int64_t n = 0;
  if (fread(&type, 4, 1, fp) != 1 || fread(&n, 8, 1, fp) != 1) { fprintf(stderr, "h5shim: bad header\n"); exit(1); }
  for (int64_t i = 0; i < n; i++) {
    double v = 0.0;
    size_t ok = 0;
    if (type == 0) { double x; ok = fread(&x, 8, 1, fp); v = x; }
    else if (type == 1) { int64_t x; ok = fread(&x, 8, 1, fp); v = (double)x; }
    else if (type == 2) { int32_t x; ok = fread(&x, 4, 1, fp); v = (double)x; }
    else { uint8_t x; ok = fread(&x, 1, 1, fp); v = (double)x; }
    if (ok != 1) { fprintf(stderr, "h5shim: short read\n"); exit(1); }
    if (memtype == H5T_NATIVE_DOUBLE) ((double *)buf)[i] = v;
    else ((int *)buf)[i] = (int)v;
  }
  return 0;
}

static herr_t H5Dclose(hid_t dset) {
  fclose(h5shim_open[dset]);
  h5shim_open[dset] = NULL;
  return 0;
}

#endif
