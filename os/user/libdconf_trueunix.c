/* ReUnix project code; not part of original Research Unix V7. */
/*
 * True Unix dconf client adapter backed by an in-memory key/value store.
 * This is a bring-up subset: it satisfies the DConfClient API used by
 * mate-desktop and stores values for the lifetime of the process.
 */

#include <dconf.h>
#include <stdlib.h>
#include <string.h>

#define DCONF_MAX_ENTRIES 128

struct _DConfClient {
    gsize g_type;
    guint ref_count;
};

struct dconf_entry {
    int used;
    char *key;
    char *value;
};

static struct dconf_entry entries[DCONF_MAX_ENTRIES];

DConfClient *dconf_client_new(void)
{
    DConfClient *client = (DConfClient *)calloc(1, sizeof(DConfClient));
    if (client != NULL)
        client->ref_count = 1U;
    return client;
}

void dconf_client_sync(DConfClient *client)
{
    (void)client;
}

static char *variant_to_string(GVariant *value)
{
    const char *type;

    if (value == NULL)
        return NULL;
    type = g_variant_get_type_string(value);
    if (strcmp(type, "s") == 0)
        return g_strdup(g_variant_get_string(value, NULL));
    if (strcmp(type, "i") == 0)
        return g_strdup_printf("%d", g_variant_get_int32(value));
    if (strcmp(type, "u") == 0)
        return g_strdup_printf("%u", (unsigned)g_variant_get_uint32(value));
    if (strcmp(type, "b") == 0)
        return g_strdup(g_variant_get_boolean(value) ? "true" : "false");
    return NULL;
}

gboolean dconf_client_write_sync(DConfClient *client, const gchar *key,
                                 GVariant *value, gchar **tag,
                                 void *cancellable, GError **error)
{
    int i;
    int free_slot = -1;

    (void)client;
    (void)cancellable;
    (void)error;
    if (tag != NULL)
        *tag = NULL;
    if (key == NULL)
        return FALSE;

    for (i = 0; i < DCONF_MAX_ENTRIES; i++) {
        if (entries[i].used && strcmp(entries[i].key, key) == 0) {
            if (value == NULL) {
                free(entries[i].key);
                free(entries[i].value);
                entries[i].used = 0;
            } else {
                char *text = variant_to_string(value);
                free(entries[i].value);
                entries[i].value = text;
            }
            return TRUE;
        }
        if (!entries[i].used && free_slot < 0)
            free_slot = i;
    }

    if (value == NULL)
        return TRUE;
    if (free_slot < 0)
        return FALSE;
    entries[free_slot].key = g_strdup(key);
    entries[free_slot].value = variant_to_string(value);
    entries[free_slot].used = 1;
    return TRUE;
}

GVariant *dconf_client_read(DConfClient *client, const gchar *key)
{
    int i;

    (void)client;
    if (key == NULL)
        return NULL;
    for (i = 0; i < DCONF_MAX_ENTRIES; i++) {
        if (entries[i].used && strcmp(entries[i].key, key) == 0)
            return g_variant_new_string(entries[i].value != NULL ? entries[i].value : "");
    }
    return NULL;
}

void dconf_client_watch_fast(DConfClient *client, const gchar *key)
{
    (void)client;
    (void)key;
}

gchar **dconf_client_list(DConfClient *client, const gchar *dir, int *length)
{
    gchar **out = (gchar **)calloc(1, sizeof(gchar *));

    (void)client;
    (void)dir;
    if (length != NULL)
        *length = 0;
    return out;
}

gboolean dconf_is_rel_dir(const gchar *rel, GError **error)
{
    gsize len;

    (void)error;
    if (rel == NULL || rel[0] == '\0')
        return FALSE;
    len = strlen(rel);
    return rel[len - 1] == '/';
}
