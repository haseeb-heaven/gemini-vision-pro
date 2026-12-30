/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Native IA-32 ELF32 ET_DYN shared-object loader (v7_dlopen / v7_dlsym / v7_dlclose)
 * backed by ReUnix kernel mmap() / munmap().
 */

#include "v7_dl.h"
#include "v7_sys.h"

#define DL_ET_DYN        3U
#define DL_EM_386        3U
#define DL_PT_LOAD       1U
#define DL_PT_DYNAMIC    2U
#define DL_MAX_PHDRS     16U
#define DL_MAX_HANDLES   8

#define DL_DT_NULL       0
#define DL_DT_PLTRELSZ   2
#define DL_DT_HASH       4
#define DL_DT_STRTAB     5
#define DL_DT_SYMTAB     6
#define DL_DT_REL        17
#define DL_DT_RELSZ      18
#define DL_DT_JMPREL     23

#define DL_R_386_32        1U
#define DL_R_386_PC32      2U
#define DL_R_386_GLOB_DAT  6U
#define DL_R_386_JMP_SLOT  7U
#define DL_R_386_RELATIVE  8U

struct dl_ehdr {
	uint8_t  e_ident[16];
	uint16_t e_type;
	uint16_t e_machine;
	uint32_t e_version;
	uint32_t e_entry;
	uint32_t e_phoff;
	uint32_t e_shoff;
	uint32_t e_flags;
	uint16_t e_ehsize;
	uint16_t e_phentsize;
	uint16_t e_phnum;
	uint16_t e_shentsize;
	uint16_t e_shnum;
	uint16_t e_shstrndx;
};

struct dl_phdr {
	uint32_t p_type;
	uint32_t p_offset;
	uint32_t p_vaddr;
	uint32_t p_paddr;
	uint32_t p_filesz;
	uint32_t p_memsz;
	uint32_t p_flags;
	uint32_t p_align;
};

struct dl_dyn {
	int32_t  d_tag;
	uint32_t d_val;
};

struct dl_sym {
	uint32_t st_name;
	uint32_t st_value;
	uint32_t st_size;
	uint8_t  st_info;
	uint8_t  st_other;
	uint16_t st_shndx;
};

struct dl_rel {
	uint32_t r_offset;
	uint32_t r_info;
};

struct dl_handle {
	int used;
	int is_self;
	uint32_t map_base;
	uint32_t map_len;
	uint32_t load_bias;
	const struct dl_sym *symtab;
	const char *strtab;
	uint32_t nsyms;
};

static struct dl_handle dl_handles[DL_MAX_HANDLES];

static int dl_streq(const char *a, const char *b)
{
	while (*a || *b) {
		if (*a != *b)
			return 0;
		a++;
		b++;
	}
	return 1;
}

static int read_exact(int fd, int32_t off, void *buf, uint32_t sz)
{
	uint32_t done = 0;

	if (v7_lseek(fd, off, 0) < 0)
		return -1;
	while (done < sz) {
		int n = v7_read(fd, (uint8_t *)buf + done, sz - done);
		if (n <= 0)
			return -1;
		done += (uint32_t)n;
	}
	return 0;
}

static void apply_rel_table(uint32_t load_bias, const struct dl_sym *symtab,
    uint32_t nsyms, const struct dl_rel *rels, uint32_t relsz)
{
	uint32_t count = relsz / sizeof(struct dl_rel);
	uint32_t i;

	for (i = 0; i < count; i++) {
		uint32_t type = rels[i].r_info & 0xffU;
		uint32_t sym_idx = rels[i].r_info >> 8;
		uint32_t *where = (uint32_t *)(load_bias + rels[i].r_offset);
		uint32_t sym_addr = 0;

		if (sym_idx > 0 && sym_idx < nsyms && symtab != NULL &&
		    symtab[sym_idx].st_shndx != 0) {
			sym_addr = load_bias + symtab[sym_idx].st_value;
		}
		if (type == DL_R_386_RELATIVE) {
			*where += load_bias;
		} else if (type == DL_R_386_32) {
			*where += sym_addr;
		} else if (type == DL_R_386_PC32) {
			*where += sym_addr - (uint32_t)where;
		} else if (type == DL_R_386_GLOB_DAT || type == DL_R_386_JMP_SLOT) {
			*where = sym_addr;
		}
	}
}

void *v7_dlopen(const char *path)
{
	int fd;
	struct dl_ehdr ehdr;
	struct dl_phdr phdrs[DL_MAX_PHDRS];
	uint32_t min_vaddr = 0xffffffffU;
	uint32_t max_vaddr = 0;
	uint32_t dyn_vaddr = 0;
	struct v7_mmap_req mreq;
	uint32_t map_base;
	uint32_t map_len;
	uint32_t load_bias;
	uint32_t i;
	int slot = -1;
	const struct dl_dyn *dyn;
	const struct dl_sym *symtab = NULL;
	const char *strtab = NULL;
	const uint32_t *hashtab = NULL;
	const struct dl_rel *rel = NULL;
	uint32_t relsz = 0;
	const struct dl_rel *jmprel = NULL;
	uint32_t pltrelsz = 0;
	uint32_t nsyms = 0;

	if (path == NULL) {
		for (i = 0; i < DL_MAX_HANDLES; i++) {
			if (!dl_handles[i].used) {
				dl_handles[i].map_base = 0;
				dl_handles[i].map_len = 0;
				dl_handles[i].load_bias = 0;
				dl_handles[i].symtab = NULL;
				dl_handles[i].strtab = NULL;
				dl_handles[i].nsyms = 0;
				dl_handles[i].used = 1;
				dl_handles[i].is_self = 1;
				return &dl_handles[i];
			}
		}
		return NULL;
	}
	for (i = 0; i < DL_MAX_HANDLES; i++) {
		if (!dl_handles[i].used) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0)
		return NULL;

	fd = v7_open(path, 0);
	if (fd < 0)
		return NULL;
	if (read_exact(fd, 0, &ehdr, sizeof(ehdr)) < 0) {
		v7_close(fd);
		return NULL;
	}
	if (ehdr.e_ident[0] != 0x7f || ehdr.e_ident[1] != 'E' ||
	    ehdr.e_ident[2] != 'L' || ehdr.e_ident[3] != 'F' ||
	    ehdr.e_ident[4] != 1 || ehdr.e_ident[5] != 1 ||
	    ehdr.e_type != DL_ET_DYN || ehdr.e_machine != DL_EM_386 ||
	    ehdr.e_phnum == 0 || ehdr.e_phnum > DL_MAX_PHDRS ||
	    ehdr.e_phentsize != sizeof(struct dl_phdr)) {
		v7_close(fd);
		return NULL;
	}
	if (read_exact(fd, (int32_t)ehdr.e_phoff, phdrs,
	    ehdr.e_phnum * sizeof(struct dl_phdr)) < 0) {
		v7_close(fd);
		return NULL;
	}

	for (i = 0; i < ehdr.e_phnum; i++) {
		if (phdrs[i].p_type == DL_PT_LOAD && phdrs[i].p_memsz > 0) {
			if (phdrs[i].p_vaddr < min_vaddr)
				min_vaddr = phdrs[i].p_vaddr;
			if (phdrs[i].p_vaddr + phdrs[i].p_memsz > max_vaddr)
				max_vaddr = phdrs[i].p_vaddr + phdrs[i].p_memsz;
		} else if (phdrs[i].p_type == DL_PT_DYNAMIC) {
			dyn_vaddr = phdrs[i].p_vaddr;
		}
	}
	if (max_vaddr <= min_vaddr || dyn_vaddr == 0) {
		v7_close(fd);
		return NULL;
	}

	min_vaddr &= ~4095U;
	map_len = max_vaddr - min_vaddr;
	mreq.addr = 0;
	mreq.len = map_len;
	mreq.prot = V7_PROT_READ | V7_PROT_WRITE | V7_PROT_EXEC;
	mreq.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
	mreq.fd = -1;
	mreq.offset = 0;
	map_base = v7_mmap_raw(&mreq);
	if (map_base == 0 || map_base == (uint32_t)-1) {
		v7_close(fd);
		return NULL;
	}
	load_bias = map_base - min_vaddr;

	for (i = 0; i < ehdr.e_phnum; i++) {
		if (phdrs[i].p_type == DL_PT_LOAD && phdrs[i].p_filesz > 0) {
			if (read_exact(fd, (int32_t)phdrs[i].p_offset,
			    (void *)(load_bias + phdrs[i].p_vaddr),
			    phdrs[i].p_filesz) < 0) {
				v7_munmap(map_base, map_len);
				v7_close(fd);
				return NULL;
			}
		}
	}
	v7_close(fd);

	dyn = (const struct dl_dyn *)(load_bias + dyn_vaddr);
	while (dyn->d_tag != DL_DT_NULL) {
		if (dyn->d_tag == DL_DT_SYMTAB)
			symtab = (const struct dl_sym *)(load_bias + dyn->d_val);
		else if (dyn->d_tag == DL_DT_STRTAB)
			strtab = (const char *)(load_bias + dyn->d_val);
		else if (dyn->d_tag == DL_DT_HASH)
			hashtab = (const uint32_t *)(load_bias + dyn->d_val);
		else if (dyn->d_tag == DL_DT_REL)
			rel = (const struct dl_rel *)(load_bias + dyn->d_val);
		else if (dyn->d_tag == DL_DT_RELSZ)
			relsz = dyn->d_val;
		else if (dyn->d_tag == DL_DT_JMPREL)
			jmprel = (const struct dl_rel *)(load_bias + dyn->d_val);
		else if (dyn->d_tag == DL_DT_PLTRELSZ)
			pltrelsz = dyn->d_val;
		dyn++;
	}

	if (symtab == NULL || strtab == NULL || hashtab == NULL) {
		v7_munmap(map_base, map_len);
		return NULL;
	}
	nsyms = hashtab[1];

	if (rel != NULL && relsz > 0)
		apply_rel_table(load_bias, symtab, nsyms, rel, relsz);
	if (jmprel != NULL && pltrelsz > 0)
		apply_rel_table(load_bias, symtab, nsyms, jmprel, pltrelsz);

	dl_handles[slot].used = 1;
	dl_handles[slot].map_base = map_base;
	dl_handles[slot].map_len = map_len;
	dl_handles[slot].load_bias = load_bias;
	dl_handles[slot].symtab = symtab;
	dl_handles[slot].strtab = strtab;
	dl_handles[slot].nsyms = nsyms;
	return &dl_handles[slot];
}

void *v7_dlsym(void *handle, const char *name)
{
	struct dl_handle *h = (struct dl_handle *)handle;
	uint32_t i;

	if (h == NULL || !h->used || name == NULL)
		return NULL;
	if (h->is_self)
		return NULL;
	for (i = 0; i < h->nsyms; i++) {
		if (h->symtab[i].st_shndx == 0)
			continue;
		if (dl_streq(h->strtab + h->symtab[i].st_name, name))
			return (void *)(h->load_bias + h->symtab[i].st_value);
	}
	return NULL;
}

int v7_dlclose(void *handle)
{
	struct dl_handle *h = (struct dl_handle *)handle;

	if (h == NULL || !h->used)
		return -1;
	if (h->is_self) {
		h->used = 0;
		h->is_self = 0;
		return 0;
	}
	v7_munmap(h->map_base, h->map_len);
	h->used = 0;
	h->map_base = 0;
	h->map_len = 0;
	h->load_bias = 0;
	h->symtab = NULL;
	h->strtab = NULL;
	h->nsyms = 0;
	return 0;
}
