/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <dlfcn.h>

typedef int (*add_fn)(int, int);

int main(void)
{
    void *h;
    add_fn fn;

    h = dlopen("/usr/lib/libutest.so", RTLD_LAZY);
    CONF_CHECK(h != NULL, "dlopen RTLD_LAZY");
    if (h != NULL) {
        fn = (add_fn)dlsym(h, "utest_add");
        CONF_CHECK(fn != NULL && fn(3, 4) == 7, "lazy symbol resolves");
        CONF_CHECK(dlclose(h) == 0, "dlclose lazy handle");
    }
    h = dlopen("/usr/lib/libutest.so", RTLD_NOW | RTLD_GLOBAL);
    CONF_CHECK(h != NULL, "dlopen RTLD_NOW|RTLD_GLOBAL");
    if (h != NULL)
        CONF_CHECK(dlclose(h) == 0, "dlclose global handle");
    return conf_finish();
}
