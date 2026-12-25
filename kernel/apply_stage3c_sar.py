"""Apply the SCV45 stage 3c SAR ramdisk kernel patch to a Samsung SM-N975J
4.14.190 source tree. No device operations.

Usage: python3 kernel/apply_stage3c_sar.py /path/to/kernel/source

Based on LineageOS/android_kernel_samsung_exynos9820 init/sar_ramdisk
(GPL-2.0, Copyright (c) 2021-2024 Tim Zimmermann <tim@linux4.de>).
bootimg.h is Apache-2.0 from AOSP.

Changes vs upstream:
- initialize rd_offset
- validate BOOT_MAGIC and page_size
- treat ramdisk_size == 0 as stock SAR fallback (stage 3c, no payload)
- use kvmalloc/kvfree
- set ramdisk_execute_command to /init when a SAR ramdisk was loaded,
  preserving the stock fallback when none was loaded
- CONFIG_ANDROID_BOOT_PARTITION="/dev/sda20" measured on SCV45
"""
from pathlib import Path
import sys

BOOTIMG_H = r'''/*
 * Copyright (C) 2007 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <linux/types.h>

#define BOOT_MAGIC "ANDROID!"
#define BOOT_MAGIC_SIZE 8
#define BOOT_NAME_SIZE 16
#define BOOT_ARGS_SIZE 512
#define BOOT_EXTRA_ARGS_SIZE 1024

struct boot_img_hdr_v1 {
	uint8_t magic[BOOT_MAGIC_SIZE];
	uint32_t kernel_size;
	uint32_t kernel_addr;
	uint32_t ramdisk_size;
	uint32_t ramdisk_addr;
	uint32_t second_size;
	uint32_t second_addr;
	uint32_t tags_addr;
	uint32_t page_size;
	union {
		uint32_t header_version;
		uint32_t dt_size;
	};
	uint32_t os_version;
	uint8_t name[BOOT_NAME_SIZE];
	uint8_t cmdline[BOOT_ARGS_SIZE];
	uint32_t id[8];
	uint8_t extra_cmdline[BOOT_EXTRA_ARGS_SIZE];
	uint32_t recovery_dtbo_size;
	uint64_t recovery_dtbo_offset;
	uint32_t header_size;
} __attribute__((packed));
'''

SAR_C = r'''/*
 * Copyright (c) 2021-2024 Tim Zimmermann <tim@linux4.de>
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 2 as
 * published by the Free Software Foundation.
 *
 * Modified for SM-N975J SCV45: initialize rd_offset, validate header,
 * treat ramdisk_size == 0 as no ramdisk (stock SAR fallback).
 */
#include "bootimg.h"
#include "../do_mounts.h"

#include <linux/syscalls.h>
#include <linux/string.h>
#include <linux/mm.h>
#include <linux/init.h>

extern int sar_ramdisk_loaded;
extern void clean_rootfs(void);
extern void flush_delayed_fput(void);
extern char *unpack_to_rootfs(char *buf, unsigned long len);

int __init mount_sar_ramdisk(char *name)
{
	struct boot_img_hdr_v1 header;
	unsigned int rd_offset = 0;
	int fd;
	int res = 0;
	char *buf;

	fd = sys_open(name, O_RDONLY, 0);
	if (fd < 0) {
		pr_err("SAR_RD: Failed to open %s: Error %d\n", name, fd);
		return 0;
	}

	if (sys_read(fd, (char *)&header, sizeof(header)) != sizeof(header)) {
		pr_err("SAR_RD: Failed to read bootimage header\n");
		goto clean_nobuf;
	}

	if (memcmp(header.magic, BOOT_MAGIC, BOOT_MAGIC_SIZE) != 0) {
		pr_err("SAR_RD: Invalid boot image magic\n");
		goto clean_nobuf;
	}

	if (header.page_size == 0 || (header.page_size & (header.page_size - 1))) {
		pr_err("SAR_RD: Invalid page_size %u\n", header.page_size);
		goto clean_nobuf;
	}

	if (header.ramdisk_size == 0) {
		pr_info("SAR_RD: No ramdisk in boot image, falling back to stock SAR\n");
		goto clean_nobuf;
	}

	rd_offset += round_up(sizeof(header), header.page_size);
	rd_offset += round_up(header.kernel_size, header.page_size);

	pr_info("SAR_RD: Loading ramdisk (%u bytes) at offset %u\n",
		header.ramdisk_size, rd_offset);

	if (sys_lseek(fd, rd_offset, 0) != rd_offset) {
		pr_err("SAR_RD: Failed to seek to %u\n", rd_offset);
		goto clean_nobuf;
	}

	buf = kvmalloc(header.ramdisk_size, GFP_KERNEL);
	if (!buf) {
		pr_err("SAR_RD: Out of memory\n");
		goto clean_nobuf;
	}

	if (sys_read(fd, buf, header.ramdisk_size) != header.ramdisk_size) {
		pr_err("SAR_RD: EOF while reading ramdisk\n");
		goto clean;
	}

	clean_rootfs();
	res = !unpack_to_rootfs(buf, header.ramdisk_size);
	flush_delayed_fput();
	load_default_modules();

clean:
	kvfree(buf);
clean_nobuf:
	sys_close(fd);

	if (res) {
		sar_ramdisk_loaded = 1;
		pr_info("SAR_RD: Successfully loaded ramdisk\n");
	} else {
		pr_err("SAR_RD: Failed to load ramdisk\n");
	}

	return res;
}
'''

KCONFIG = r'''menu "Android ramdisk loader"

config ANDROID_SAR_RAMDISK
	bool "Load ramdisk from boot.img"
	default y if ANDROID_SYSTEM_AS_ROOT
	help
	  Support for loading a ramdisk from a partition containing an
	  Android boot.img. Useful if the bootloader does not load the
	  ramdisk itself.

if ANDROID_SAR_RAMDISK

config ANDROID_BOOT_PARTITION
	string "Android boot partition"
	default "/dev/sda20"

endif

endmenu
'''

MAKEFILE = "obj-$(CONFIG_ANDROID_SAR_RAMDISK) += sar_ramdisk.o\n"

DO_MOUNTS_BLOCK = '''#ifdef CONFIG_ANDROID_SAR_RAMDISK
	if (android_bootmode != 2) {
		dev_t android_bootpart;

		pr_info("SAR_RD: Waiting for boot partition %s...\\n",
			CONFIG_ANDROID_BOOT_PARTITION);
		while (driver_probe_done() != 0 ||
		       (android_bootpart = name_to_dev_t(CONFIG_ANDROID_BOOT_PARTITION)) == 0)
			msleep(5);
		async_synchronize_full();

		create_dev("/dev/android_boot", android_bootpart);

		if (mount_sar_ramdisk("/dev/android_boot")) {
			ROOT_DEV = Root_RAM0;
			return;
		}
	}
#endif
'''


def replace_once(text, old, new, label):
    if new in text:
        return text
    if old not in text:
        raise SystemExit(f"marker not found: {label}")
    return text.replace(old, new, 1)


def main():
    root = Path(sys.argv[1]).resolve()
    d = root / "init" / "sar_ramdisk"
    d.mkdir(parents=True, exist_ok=True)
    (d / "bootimg.h").write_text(BOOTIMG_H)
    (d / "sar_ramdisk.c").write_text(SAR_C)
    (d / "Kconfig").write_text(KCONFIG)
    (d / "Makefile").write_text(MAKEFILE)

    p = root / "init" / "Kconfig"
    text = p.read_text()
    if "init/sar_ramdisk/Kconfig" not in text:
        text += '\nsource "init/sar_ramdisk/Kconfig"\n'
        p.write_text(text)

    p = root / "init" / "Makefile"
    text = p.read_text()
    text = text.replace("obj- += sar_ramdisk/\n", "")
    text = text.replace("obj-$(CONFIG_ANDROID_SAR_RAMDISK) += sar_ramdisk/\n", "")
    text = replace_once(
        text,
        "obj-$(CONFIG_BLK_DEV_INITRD)   += initramfs.o\n",
        "obj-$(CONFIG_BLK_DEV_INITRD)   += initramfs.o\n"
        "obj-$(CONFIG_ANDROID_SAR_RAMDISK) += sar_ramdisk/\n",
        "init/Makefile")
    p.write_text(text)

    p = root / "init" / "do_mounts.c"
    text = p.read_text()
    if "sar_ramdisk_loaded" not in text:
        text = replace_once(
            text, "dev_t ROOT_DEV;\n",
            '''dev_t ROOT_DEV;

#ifdef CONFIG_ANDROID_SAR_RAMDISK
int sar_ramdisk_loaded;
static int __initdata android_bootmode;

extern int mount_sar_ramdisk(char *name);

static int __init android_bootmode_setup(char *str)
{
	android_bootmode = simple_strtol(str, NULL, 0);
	return 1;
}
__setup("bootmode=", android_bootmode_setup);
#endif
''', "do_mounts header")
    # Repair a previously mangled insertion if present.
    bad_start = text.find("SAR_RD: Waiting for boot partition %s...\n\",")
    if bad_start != -1:
        block_start = text.rfind("#ifdef CONFIG_ANDROID_SAR_RAMDISK", 0, bad_start)
        block_end = text.find("#endif\n", bad_start)
        if block_start != -1 and block_end != -1:
            text = text[:block_start] + DO_MOUNTS_BLOCK + text[block_end + 7:]
    if "SAR_RD: Waiting for boot partition" not in text:
        marker = '#ifdef CONFIG_BLOCK\n\t{\n\t\tint err = create_dev("/dev/root", ROOT_DEV);'
        text = replace_once(text, marker, DO_MOUNTS_BLOCK + marker,
                            "do_mounts mount_root")
    p.write_text(text)

    p = root / "init" / "initramfs.c"
    text = p.read_text()
    text = text.replace(
        "static char * __init unpack_to_rootfs(char *buf, unsigned long len)",
        "char * __init unpack_to_rootfs(char *buf, unsigned long len)", 1)
    text = text.replace(
        "static void __init clean_rootfs(void)",
        "void __init clean_rootfs(void)", 1)
    p.write_text(text)

    p = root / "init" / "main.c"
    text = p.read_text()
    # Remove older variants of the SAR post-prepare_namespace hook.
    for old_hook in (
        '''\t\tprepare_namespace();
#ifdef CONFIG_ANDROID_SAR_RAMDISK
\t\t{
\t\t\textern int sar_ramdisk_loaded;
\t\t\tif (sar_ramdisk_loaded)
\t\t\t\tramdisk_execute_command = "/init";
\t\t}
#endif
''',
        '''\t\tprepare_namespace();
#ifdef CONFIG_ANDROID_SAR_RAMDISK
\t\textern int sar_ramdisk_loaded;
\t\tif (sar_ramdisk_loaded)
\t\t\tramdisk_execute_command = "/init";
#endif
''',
    ):
        text = text.replace(old_hook, '\t\tprepare_namespace();\n')
    old = '''\tif (sys_access((const char __user *) ramdisk_execute_command, 0) != 0) {
\t\tramdisk_execute_command = NULL;
\t\tprepare_namespace();
\t}
'''
    new = '''\tif (sys_access((const char __user *) ramdisk_execute_command, 0) != 0) {
\t\tramdisk_execute_command = NULL;
\t\tprepare_namespace();
#ifdef CONFIG_ANDROID_SAR_RAMDISK
\t\tif (sar_ramdisk_loaded)
\t\t\tramdisk_execute_command = "/init";
#endif
\t}
'''
    text = replace_once(text, old, new, "main.c")
    if "extern int sar_ramdisk_loaded;" not in text.split("kernel_init_freeable")[0]:
        text = replace_once(
            text, "static char *ramdisk_execute_command;\n",
            "static char *ramdisk_execute_command;\n"
            "#ifdef CONFIG_ANDROID_SAR_RAMDISK\nextern int sar_ramdisk_loaded;\n#endif\n",
            "main.c extern")
    p.write_text(text)

    p = root / "arch" / "arm64" / "configs" / "d2q_jpn_kdi_defconfig"
    text = p.read_text()
    if "CONFIG_ANDROID_SAR_RAMDISK" not in text:
        text += '''
CONFIG_ANDROID_SAR_RAMDISK=y
CONFIG_ANDROID_BOOT_PARTITION="/dev/sda20"
'''
        p.write_text(text)

    print("stage3c SAR patch applied to", root)


if __name__ == "__main__":
    main()
