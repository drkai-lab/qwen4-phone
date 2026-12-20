#!/usr/bin/env python3
"""Host tests for wave-2 prototypes: suffix.h, phrase.h, dense_q8.h. Synthetic inputs only."""
import os, subprocess, tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "suffix.h"
#include "phrase.h"
#include "dense_q8.h"
static int fails;
#define CK(c) do { if (!(c)) { printf("FAIL %d %s\n", __LINE__, #c); fails++; } } while (0)
static float h2f(uint16_t h){ int s=h>>15,e=(h>>10)&31,f=h&1023;
  if(e==0) return (s?-1:1)*ldexpf(f/1024.0f,-14); if(e==31) return s?-1e30f:1e30f;
  return (s?-1:1)*ldexpf(1+f/1024.0f,e-15); }
int main(void){
  // suffix: longest match wins, continuation copied, extension past copied segment
  int ctx[] = {1,2,3,4,5, 9,9, 1,2,3,4,5,6,7, 8,8, 3,4,5};
  int out[16]; int nd = nord_suffix_extend(ctx, 19, 0, 8, 3, 16, out);
  CK(nd >= 2 && out[0]==6 && out[1]==7);            // suffix 3,4,5 -> earlier 1..7 segment gives 6,7
  // extension: draft tail already present (MTP), suffix extends it
  int seq[] = {10,11,12,13,14,15, 0,0, 12,13,14};  // ctx len 8, drafted 12,13,14
  nd = nord_suffix_extend(seq, 8, 3, 4, 3, 16, out);
  CK(nd >= 1 && out[0]==15);
  // no match -> 0; minmatch respected
  int ctx2[] = {1,2,3,4,5,6};
  CK(nord_suffix_extend(ctx2, 6, 0, 4, 3, 16, out)==0);
  CK(nord_suffix_extend(ctx, 19, 0, 8, 99, 16, out)==0);
  // phrase: learn then draft across "requests"; longest continuation kept; miss = 0
  NordPhrase *p = calloc(1, sizeof(NordPhrase));
  int stream[] = {100,101,102,103, 200,201,202,203,204,205};
  nord_phrase_learn(p, stream, 10);
  int q[] = {55,100,101,102,103};
  nd = nord_phrase_draft(p, q, 5, 12, out);
  CK(nd==6 && out[0]==200 && out[5]==205);
  int q2[] = {1,2,3,4};
  CK(nord_phrase_draft(p, q2, 4, 12, out)==0);
  CK(p->hits==1 && p->lookups==2);
  // dense_q8: dequantized Q8 block equals kernel Q4/IQ4 math for every weight
  for (int iq4 = 0; iq4 < 2; iq4++) {
    uint8_t srcb[4][18]; const uint8_t *src[4]; uint8_t ob[136];
    for (int r=0;r<4;r++){ src[r]=srcb[r];
      uint16_t d = 0x2c00 + r*0x40;                  // ~0.0625.. fp16
      memcpy(srcb[r], &d, 2);
      for (int j=0;j<16;j++) srcb[r][2+j] = (uint8_t)((r*37+j*11) & 0xff); }
    nord_dense_q8_block(src, iq4, ob);
    for (int r=0;r<4;r++){
      uint16_t d0; memcpy(&d0, srcb[r], 2); float d = h2f(d0);
      uint16_t d8b; memcpy(&d8b, ob+2*r, 2); float d8 = h2f(d8b);
      for (int k=0;k<32;k++){
        uint8_t byte = srcb[r][2 + (k%16)];
        int nib = k<16 ? (byte&15) : (byte>>4);
        float want = iq4 ? nord_iq4_kv[nib]*d/16 : (nib-8)*d/16;
        int8_t q = (int8_t)ob[8 + 16*(k/4) + 4*r + (k%4)];
        float got = q * d8;
        if (fabsf(got-want) > 1e-6f) { printf("FAIL dq8 iq4=%d r=%d k=%d got %g want %g\n", iq4,r,k,got,want); fails++; }
      }
    }
  }
  // fp16 shrink exactness on normal values
  CK(h2f(nord_fp16_shr(0x3c00,4)) == 1.0f/16);
  CK(h2f(nord_fp16_shr(0x3c00,8)) == 1.0f/256);
  printf(fails ? "%d FAILURES\n" : "wave2 headers OK\n", fails);
  return fails != 0;
}
"""
with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.c"), os.path.join(d, "t")
    open(src, "w").write(C)
    subprocess.run(["cc","-O2","-I",os.path.join(ROOT,"engine/nord"),src,"-o",exe,"-lm"],
                   check=True, capture_output=True, text=True)
    r = subprocess.run([exe], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    assert r.returncode == 0
print("ALL PASS")
