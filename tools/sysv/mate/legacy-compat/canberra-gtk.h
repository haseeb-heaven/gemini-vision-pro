/*
 * ReUnix project code; not part of original Research Unix V7.
 *
 * Minimal libcanberra-gtk compatibility surface for the MATE 1.10 desktop
 * over AT&T SVR4.2.  The audio event API is a no-op stub: the guest has no
 * sound daemon, and marco falls back to the classic X11 bell whenever
 * ca_context_play_full() reports failure.
 */
#ifndef REUNIX_CANBERRA_GTK_H
#define REUNIX_CANBERRA_GTK_H

#include <stdarg.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ca_context ca_context;
typedef struct ca_proplist ca_proplist;

#define CA_SUCCESS 0
#define CA_ERROR_DISABLED 1

#define CA_PROP_APPLICATION_NAME "application.name"
#define CA_PROP_APPLICATION_PROCESS_ID "application.process.id"
#define CA_PROP_CANBERRA_CACHE_CONTROL "canberra.cache.control"
#define CA_PROP_EVENT_DESCRIPTION "event.description"
#define CA_PROP_EVENT_ID "event.id"
#define CA_PROP_WINDOW_HEIGHT "window.height"
#define CA_PROP_WINDOW_HPOS "window.hpos"
#define CA_PROP_WINDOW_NAME "window.name"
#define CA_PROP_WINDOW_VPOS "window.vpos"
#define CA_PROP_WINDOW_WIDTH "window.width"
#define CA_PROP_WINDOW_X "window.x"
#define CA_PROP_WINDOW_X11_SCREEN "window.x11.screen"
#define CA_PROP_WINDOW_X11_XID "window.x11.xid"
#define CA_PROP_WINDOW_Y "window.y"

ca_context *ca_gtk_context_get(void);
int ca_context_play(ca_context *c, uint32_t id, ...);
int ca_context_play_full(ca_context *c, uint32_t id, ca_proplist *p,
                         void *cb, void *userdata);
int ca_proplist_create(ca_proplist **p);
void ca_proplist_destroy(ca_proplist *p);
int ca_proplist_sets(ca_proplist *p, const char *key, const char *value);
int ca_proplist_setf(ca_proplist *p, const char *key, const char *format, ...);

#ifdef __cplusplus
}
#endif

#endif /* REUNIX_CANBERRA_GTK_H */
