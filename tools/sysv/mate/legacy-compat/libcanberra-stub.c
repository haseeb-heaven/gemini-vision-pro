/*
 * ReUnix project code; not part of original Research Unix V7.
 *
 * No-op libcanberra implementation for the MATE 1.10 desktop over AT&T
 * SVR4.2.  Every call reports CA_ERROR_DISABLED so callers (marco, the
 * panel volume applet) fall back to the classic X11 bell.
 */
#include "canberra-gtk.h"

#include <stddef.h>

static ca_context ca_context_singleton;

ca_context *ca_gtk_context_get(void)
{
    return &ca_context_singleton;
}

int ca_context_play(ca_context *c, uint32_t id, ...)
{
    (void)c;
    (void)id;
    return CA_ERROR_DISABLED;
}

int ca_context_play_full(ca_context *c, uint32_t id, ca_proplist *p,
                         void *cb, void *userdata)
{
    (void)c;
    (void)id;
    (void)p;
    (void)cb;
    (void)userdata;
    return CA_ERROR_DISABLED;
}

int ca_proplist_create(ca_proplist **p)
{
    (void)p;
    return CA_ERROR_DISABLED;
}

void ca_proplist_destroy(ca_proplist *p)
{
    (void)p;
}

int ca_proplist_sets(ca_proplist *p, const char *key, const char *value)
{
    (void)p;
    (void)key;
    (void)value;
    return CA_ERROR_DISABLED;
}

int ca_proplist_setf(ca_proplist *p, const char *key, const char *format, ...)
{
    (void)p;
    (void)key;
    (void)format;
    return CA_ERROR_DISABLED;
}
