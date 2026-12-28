/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <dlfcn.h>

int main(void)
{
    void *h;
    void *sym;
    char *err;

    CONF_CHECK(dlerror() == NULL, "dlerror initially NULL");
    h = dlopen("/usr/lib/cf_missing_lib.so", RTLD_NOW);
    CONF_CHECK(h == NULL, "dlopen missing returns NULL");
    err = dlerror();
    CONF_CHECK(err != NULL, "dlerror reports failure");
    CONF_CHECK(dlerror() == NULL, "dlerror clears after read");
    h = dlopen("/usr/lib/libutest.so", RTLD_NOW);
    CONF_CHECK(h != NULL, "dlopen libutest.so");
    if (h != NULL) {
        sym = dlsym(h, "cf_missing_symbol");
        CONF_CHECK(sym == NULL, "dlsym missing -> NULL");
        CONF_CHECK(dlerror() != NULL, "dlerror after dlsym failure");
        sym = dlsym(h, "utest_add");
        CONF_CHECK(sym != NULL, "dlsym existing symbol");
        CONF_CHECK(dlerror() == NULL, "no error after successful dlsym");
        CONF_CHECK(dlclose(h) == 0, "dlclose");
    }
    return conf_finish();
}
