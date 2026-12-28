/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

int main(void)
{
    pthread_key_t key;
    int value = 7;

    CONF_CHECK(pthread_key_create(&key, NULL) == 0, "key_create");
    CONF_CHECK(pthread_setspecific(key, &value) == 0, "setspecific");
    CONF_CHECK(pthread_getspecific(key) == &value, "getspecific");
    CONF_CHECK(pthread_key_delete(key) == 0, "key_delete");
    return conf_finish();
}
