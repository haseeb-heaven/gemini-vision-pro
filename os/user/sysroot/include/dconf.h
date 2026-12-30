/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_DCONF_H
#define _TRUEUNIX_DCONF_H

#include <glib.h>
#include <glib-object.h>

G_BEGIN_DECLS

typedef struct _DConfClient DConfClient;

DConfClient *dconf_client_new(void);
void dconf_client_sync(DConfClient *client);
gboolean dconf_client_write_sync(DConfClient *client, const gchar *key,
                                 GVariant *value, gchar **tag,
                                 void *cancellable, GError **error);
GVariant *dconf_client_read(DConfClient *client, const gchar *key);
void dconf_client_watch_fast(DConfClient *client, const gchar *key);
gchar **dconf_client_list(DConfClient *client, const gchar *dir, int *length);
gboolean dconf_is_rel_dir(const gchar *rel, GError **error);

G_END_DECLS

#endif
