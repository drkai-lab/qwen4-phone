// NORD_DUMP_HIDDEN=/path/to/dir: dump target hidden rows for drafter training
// (quant/draft_train/README.md, format doc quant/draft_train/HIDDEN_DUMP.md).
//
// One <id>.nhd file per conversation: header "NHD1" + u32 embd, hc, n_tokens,
// flags (bit0: fp16 rows; bit1: top-k logits present, never set by this
// engine), then i32 token_ids[n_tokens], then fp16 hidden rows
// [n_tokens][hc*embd] -- row i is st->h_out for position i, the hc-wide
// residual after the last layer, before the head mixer. That is exactly the
// row the MTP head pairs with token i+1. A manifest.json sidecar in the same
// directory records id/domain/file/n_tokens/sha256 plus model stamps.
//
// Default off: nord_dump_init() reads the environment once; with the variable
// unset, empty, or "0" every entry point below is a no-op and the only cost
// on the decode path is the nord_dump_on branch check at the observe sites.
// Callers feed the same (tokens, h_out, pos0, n) tuples they pass to
// Drafter.observe; positions must be contiguous from 0 within a conversation
// or the conversation is discarded rather than written corrupt.
#pragma once
#include "nord.h"

extern int nord_dump_on;   // resolved by nord_dump_init(); 0 = off

// Validate NORD_DUMP_HIDDEN early (create the directory, check any existing
// manifest.json is mergeable) so a bad path fails before the model loads.
// Returns 0 when off or fine, -1 on a configuration error.
int nord_dump_precheck(void);

// Read NORD_DUMP_ID / NORD_DUMP_DOMAIN and stamp the model shape. Call after
// the model loads (precheck first if you want the fast failure). Returns 0
// when off or ready, -1 on a configuration error the caller should treat as
// fatal (a dump run that silently dumps nothing wastes hours).
int nord_dump_init(const Model *m, const char *model_path, int ctx);

// Start a conversation. Finalizes the previous one first if it has tokens.
// No-op when off. observe() also auto-starts, so begin() is only needed to
// delimit conversations whose first observe is not at position 0 by itself.
void nord_dump_begin(void);

// Append n committed positions pos0..pos0+n-1: tokens[i] at pos0+i with
// hidden row h[i] (hc*n_embd floats). No-op when off.
void nord_dump_observe(const int *tokens, const float *h, int pos0, int n);

// Finalize the current conversation: write <id>.nhd and update manifest.json.
// Empty conversations write nothing. No-op when off.
void nord_dump_end(void);

// Discard the current conversation (deletes the partial file). No-op when off.
void nord_dump_abort(const char *why);
