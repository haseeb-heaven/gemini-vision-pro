// ReUnix project code; not part of original Research Unix V7.
// Raw ReUnix POSIX process-group syscall stubs (syscalls 64/65) for the
// V7 demo probe: the authentic V7 C library predates getpgrp/setpgid.

		.globl _raw_getpgrp, cerror
_raw_getpgrp:	mov $64,eax
		int $0x30
		jc 1f
		ret
1:		jmp cerror

		.globl _raw_setpgid
_raw_setpgid:	mov $65,eax
		int $0x30
		jc 1f
		xor eax,eax
		ret
1:		jmp cerror
