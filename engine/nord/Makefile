SRC = main.c model.c forward.c kernels.c quant.c gguf.c pool.c draft.c dump_hidden.c gpuglue.c dspglue.c
NDK ?= $(HOME)/Android/Sdk/ndk/30.0.16248370
ACC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
all: nord-host nord-android
nord-host: $(SRC) nord.h tables.h draft.h dump_hidden.h
	gcc -O3 -march=native -g -Wall -Wno-unused-function -o $@.tmp $(SRC) -lm -lpthread && mv -f $@.tmp $@   # rename: never overwrite a running binary in place
nord-android: $(SRC) nord.h tables.h draft.h dump_hidden.h
	$(ACC) -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a55 -Wall -Wno-unused-function -DNORD_GPU -I../gpu/third_party/OpenCL-Headers -Wno-deprecated-declarations -o $@.tmp $(SRC) ../gpuoff/gpuoff.c -ldl -lm && mv -f $@.tmp $@   # rename, as nord-host

requant: tools/requant.c gguf.c quant.c nord.h
	gcc -O3 -march=native -fopenmp -Wall -o $@ tools/requant.c gguf.c quant.c -lm

# Galaxy Note10+ (Snapdragon 855 / Exynos 9825): same ISA as the Nord target, but tuned for the big
# cores that carry decode there (4x A76-class on the SD855 vs 2 on the Nord) instead of the A55s.
# Thin LTO + no-math-errno on top: verify passes at N>=4 are unpack/compute-bound (docs/HISTORY.md),
# so cross-TU inlining of the small ops is worth having; neither flag changes FP results (no fast-math).
# Cross-build verified with NDK r27c; the on-device gain is unmeasured until the phone exists.
android-note10plus: nord-android-note10plus
nord-android-note10plus: $(SRC) nord.h tables.h draft.h dump_hidden.h
	$(ACC) -O3 -flto=thin -fno-math-errno -fno-trapping-math -fomit-frame-pointer -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a76 -Wall -Wno-unused-function -DNORD_GPU -I../gpu/third_party/OpenCL-Headers -Wno-deprecated-declarations -o $@.tmp $(SRC) ../gpuoff/gpuoff.c -ldl -lm && mv -f $@.tmp $@   # rename, as nord-host
