/* ReUnix project code; not part of original Research Unix V7. */
/* Tiny C++ runtime support linked into the cross-built upstream vte-2.91
 * archive for AT&T SVR4.2. The S4 toolchain has no C++ runtime library, so
 * allocation, guard and exception entry points are provided in plain C under
 * their Itanium ABI mangled names. No exception is expected to be thrown on
 * the supported paths; the throw/unwind entry points abort loudly. */
#include <stddef.h>
#include <stdlib.h>

void *malloc(size_t);
void free(void *);
void abort(void);

void *reunix_cxx_new(unsigned int n) __asm__("_Znwj");
void *reunix_cxx_new(unsigned int n)
{
    return malloc(n ? n : 1);
}

void *reunix_cxx_new_array(unsigned int n) __asm__("_Znaj");
void *reunix_cxx_new_array(unsigned int n)
{
    return malloc(n ? n : 1);
}

void *reunix_cxx_new_nothrow(unsigned int n, const void *nt) __asm__("_ZnwjRKSt9nothrow_t");
void *reunix_cxx_new_nothrow(unsigned int n, const void *nt)
{
    (void)nt;
    return malloc(n ? n : 1);
}

void *reunix_cxx_new_array_nothrow(unsigned int n, const void *nt) __asm__("_ZnajRKSt9nothrow_t");
void *reunix_cxx_new_array_nothrow(unsigned int n, const void *nt)
{
    (void)nt;
    return malloc(n ? n : 1);
}

void reunix_cxx_delete(void *p) __asm__("_ZdlPv");
void reunix_cxx_delete(void *p)
{
    free(p);
}

void reunix_cxx_delete_array(void *p) __asm__("_ZdaPv");
void reunix_cxx_delete_array(void *p)
{
    free(p);
}

void reunix_cxx_delete_sized(void *p, unsigned int n) __asm__("_ZdlPvj");
void reunix_cxx_delete_sized(void *p, unsigned int n)
{
    (void)n;
    free(p);
}

void reunix_cxx_delete_array_sized(void *p, unsigned int n) __asm__("_ZdaPvj");
void reunix_cxx_delete_array_sized(void *p, unsigned int n)
{
    (void)n;
    free(p);
}

int reunix_cxx_guard_acquire(unsigned char *guard) __asm__("__cxa_guard_acquire");
int reunix_cxx_guard_acquire(unsigned char *guard)
{
    if (guard[0] != 0)
        return 0;
    return 1;
}

void reunix_cxx_guard_release(unsigned char *guard) __asm__("__cxa_guard_release");
void reunix_cxx_guard_release(unsigned char *guard)
{
    guard[0] = 1;
}

void reunix_cxx_guard_abort(unsigned char *guard) __asm__("__cxa_guard_abort");
void reunix_cxx_guard_abort(unsigned char *guard)
{
    guard[0] = 0;
}

int reunix_cxx_atexit(void (*func)(void *), void *arg, void *dso) __asm__("__cxa_atexit");
int reunix_cxx_atexit(void (*func)(void *), void *arg, void *dso)
{
    (void)func; (void)arg; (void)dso;
    return 0;
}

char reunix_cxx_dso_handle __asm__("__dso_handle") = 0;

int reunix_cxx_personality(int version, unsigned int actions, unsigned long long exception_class,
                           void *exception_object, void *context) __asm__("__gxx_personality_v0");
int reunix_cxx_personality(int version, unsigned int actions, unsigned long long exception_class,
                           void *exception_object, void *context)
{
    (void)version; (void)actions; (void)exception_class;
    (void)exception_object; (void)context;
    return 0;
}

void reunix_cxx_unwind_resume(void *ptr) __asm__("_Unwind_Resume");
void reunix_cxx_unwind_resume(void *ptr)
{
    (void)ptr;
    abort();
}

void *reunix_cxx_allocate_exception(unsigned int n) __asm__("__cxa_allocate_exception");
void *reunix_cxx_allocate_exception(unsigned int n)
{
    (void)n;
    abort();
    return 0;
}

void reunix_cxx_free_exception(void *p) __asm__("__cxa_free_exception");
void reunix_cxx_free_exception(void *p)
{
    (void)p;
}

void reunix_cxx_throw(void *thrown, void *type, void (*dest)(void *)) __asm__("__cxa_throw");
void reunix_cxx_throw(void *thrown, void *type, void (*dest)(void *))
{
    (void)thrown; (void)type; (void)dest;
    abort();
}

void *reunix_cxx_begin_catch(void *p) __asm__("__cxa_begin_catch");
void *reunix_cxx_begin_catch(void *p)
{
    return p;
}

void reunix_cxx_end_catch(void) __asm__("__cxa_end_catch");
void reunix_cxx_end_catch(void)
{
}

void reunix_cxx_rethrow(void) __asm__("__cxa_rethrow");
void reunix_cxx_rethrow(void)
{
    abort();
}

void *reunix_cxx_dynamic_cast(void *vptr, void *src, void *dst, long src2dst) __asm__("__dynamic_cast");
void *reunix_cxx_dynamic_cast(void *vptr, void *src, void *dst, long src2dst)
{
    (void)vptr; (void)src; (void)dst; (void)src2dst;
    return 0;
}

void reunix_cxx_pure_virtual(void) __asm__("__cxa_pure_virtual");
void reunix_cxx_pure_virtual(void)
{
    abort();
}

void reunix_cxx_deleted_virtual(void) __asm__("__cxa_deleted_virtual");
void reunix_cxx_deleted_virtual(void)
{
    abort();
}

char reunix_cxx_typeinfo_exception[16] __asm__("_ZTISt9exception") = {0};
char reunix_cxx_typeinfo_bad_alloc[16] __asm__("_ZTISt9bad_alloc") = {0};
char reunix_cxx_typeinfo_nested[16] __asm__("_ZTISt16nested_exception") = {0};

void reunix_cxx_terminate(void) __asm__("_ZSt9terminatev");
void reunix_cxx_terminate(void)
{
    abort();
}

void reunix_cxx_nested_rethrow(void) __asm__("_ZNKSt16nested_exception14rethrow_nestedEv");
void reunix_cxx_nested_rethrow(void)
{
    abort();
}

void reunix_cxx_bad_array_new_length_ctor(void) __asm__("_ZNSt20bad_array_new_lengthC1Ev");
void reunix_cxx_bad_array_new_length_ctor(void)
{
}

void reunix_cxx_bad_array_new_length_ctor2(void) __asm__("_ZNSt20bad_array_new_lengthC2Ev");
void reunix_cxx_bad_array_new_length_ctor2(void)
{
}

void reunix_cxx_bad_array_new_length_dtor(void) __asm__("_ZNSt20bad_array_new_lengthD1Ev");
void reunix_cxx_bad_array_new_length_dtor(void)
{
}

void reunix_cxx_bad_array_new_length_dtor2(void) __asm__("_ZNSt20bad_array_new_lengthD2Ev");
void reunix_cxx_bad_array_new_length_dtor2(void)
{
}

char reunix_cxx_typeinfo_bad_array_new_length[16] __asm__("_ZTISt20bad_array_new_length") = {0};
char reunix_cxx_vtable_bad_array_new_length[32] __asm__("_ZTVSt20bad_array_new_length") = {0};

void *reunix_wmemchr(const void *s, int c, unsigned int n) __asm__("wmemchr");
void *reunix_wmemchr(const void *s, int c, unsigned int n)
{
    const int *p = (const int *)s;
    unsigned int i;
    for (i = 0; i < n; i++)
        if (p[i] == c)
            return (void *)(p + i);
    return 0;
}

void reunix_cxx_exception_dtor1(void *self) __asm__("_ZNSt3__19exceptionD1Ev");
void reunix_cxx_exception_dtor1(void *self) { (void)self; }
void reunix_cxx_exception_dtor2(void *self) __asm__("_ZNSt3__19exceptionD2Ev");
void reunix_cxx_exception_dtor2(void *self) { (void)self; }
void reunix_cxx_bad_weak_ptr_dtor1(void *self) __asm__("_ZNSt3__112bad_weak_ptrD1Ev");
void reunix_cxx_bad_weak_ptr_dtor1(void *self) { (void)self; }
void reunix_cxx_bad_weak_ptr_dtor2(void *self) __asm__("_ZNSt3__112bad_weak_ptrD2Ev");
void reunix_cxx_bad_weak_ptr_dtor2(void *self) { (void)self; }
void reunix_cxx_bad_function_call_dtor1(void *self) __asm__("_ZNSt3__117bad_function_callD1Ev");
void reunix_cxx_bad_function_call_dtor1(void *self) { (void)self; }
void reunix_cxx_bad_function_call_dtor2(void *self) __asm__("_ZNSt3__117bad_function_callD2Ev");
void reunix_cxx_bad_function_call_dtor2(void *self) { (void)self; }

char reunix_cxx_typeinfo_exception2[16] __asm__("_ZTISt9exception") = {0};
char reunix_cxx_typeinfo_bad_weak_ptr[16] __asm__("_ZTINSt3__112bad_weak_ptrE") = {0};
char reunix_cxx_typeinfo_bad_function_call[16] __asm__("_ZTINSt3__117bad_function_callE") = {0};
char reunix_cxx_typeinfo_bad_variant[16] __asm__("_ZTISt29__bad_variant_access_with_msg") = {0};
char reunix_cxx_vtable_bad_weak_ptr[32] __asm__("_ZTVNSt3__112bad_weak_ptrE") = {0};
char reunix_cxx_vtable_bad_function_call[32] __asm__("_ZTVNSt3__117bad_function_callE") = {0};
char reunix_cxx_vtable_bad_variant[32] __asm__("_ZTVSt29__bad_variant_access_with_msg") = {0};
char reunix_cxx_vtable_class_type_info[32] __asm__("_ZTVN10__cxxabiv117__class_type_infoE") = {0};
char reunix_cxx_vtable_si_class_type_info[32] __asm__("_ZTVN10__cxxabiv120__si_class_type_infoE") = {0};
char reunix_cxx_vtable_vmi_class_type_info[32] __asm__("_ZTVN10__cxxabiv121__vmi_class_type_infoE") = {0};

void reunix_cxx_exception_dtor1_std(void *self) __asm__("_ZNSt9exceptionD1Ev");
void reunix_cxx_exception_dtor1_std(void *self) { (void)self; }
void reunix_cxx_exception_dtor2_std(void *self) __asm__("_ZNSt9exceptionD2Ev");
void reunix_cxx_exception_dtor2_std(void *self) { (void)self; }
