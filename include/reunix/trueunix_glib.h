/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_TRUEUNIX_GLIB_H
#define REUNIX_TRUEUNIX_GLIB_H

#include <stddef.h>
#include <stdint.h>

/*
 * This header is the public boundary for the locally-built GSettings
 * schema database that backs the glib/GLib shim used by marco and other
 * MATE components inside the ReUnix QEMU VM.
 *
 * It deliberately belongs to the ReUnix project, not to original Research
 * Unix V7. The historical V7 headers and source under kernel/, userland/,
 * utils/, and shell/ remain untouched.
 */

/* Reuse the project's wire-format types for schema objects so the shim and
 * the schema DB agree on struct layout without pulling in a full GLib header
 * into the freestanding V7 user runtime. */
typedef uint32_t guint;
typedef uint32_t gsize;
typedef int32_t gboolean;
typedef int32_t gint;
typedef uintptr_t gpointer;
typedef int (*GCompareFunc)(const void *, const void *);
typedef void (*GDestroyNotify)(void *);

/* GLib singly-linked list node used by g_settings_schema_list_keys. */
struct GSList {
    gpointer data;
    struct GSList *next;
};
typedef struct GSList GSList;

/* Minimal GType-like constant used to tag our schema objects. */
#define G_TYPE_INVALID 0U
#define G_TYPE_STRING 1U
#define G_TYPE_BOOLEAN 2U

/* The schema object the shim hands to GSettings. The layout must match what
 * libglib_trueunix.c registers as the GSettingsSchema "type". */
struct _GSettingsSchema {
    gsize g_type;
    guint ref_count;
    char *id;
    char *path;
    struct _SchemaKey {
        char *name;
        char *default_string;
        int type;
        struct _SchemaKey *next;
    } *keys;
    struct _GSettingsSchema *next;
};
typedef struct _GSettingsSchema GSettingsSchema;

/* Public schema-DB operations used by the glib shim. */

/*
 * Allocate and return a new schema object with ref_count == 1.
 * The returned object has no id/path/keys yet; the database populates those
 * when it scans /usr/share/glib-2.0/schemas/*.xml.
 */
GSettingsSchema *g_settings_schema_alloc(void);

/*
 * Unreference a schema object. When ref_count reaches 0, the object and its
 * id/path/keys are freed.
 */
void g_settings_schema_unref(GSettingsSchema *schema);

/*
 * Duplicate a schema (deep copy of id/path/keys). Used by GSettings when it
 * wants to hold its own reference to the schema behind a settings object.
 */
GSettingsSchema *g_settings_schema_dup(const GSettingsSchema *src);

/*
 * Return a linked list of the key names in `schema`. Each link's data points
 * to a heap-allocated copy of the key name. The caller must free the list with
 * g_slist_free_full(list, g_free) or equivalent.
 *
 * This is the function marco calls through g_settings_schema_list_keys() when
 * it initialises workspace_names[]. Before the schema DB is populated, this
 * returns NULL; after scanning, it returns the real workspace-names key (and
 * any other keys in the installed marco.xml).
 */
GSList *g_settings_schema_list_keys(const GSettingsSchema *schema);

/*
 * Return the default value text for `key` in `schema`, or NULL if the key is
 * not present. The returned pointer points at the schema's internal storage
 * and is valid until the schema is unreffed to zero.
 *
 * Used by the typed g_settings_get_* implementations to return schema defaults
 * when no user value has been written yet.
 */
const char *g_settings_schema_get_key_default(const GSettingsSchema *schema,
                                               const char *key);

/*
 * Return TRUE if `key` is declared as a boolean key in `schema`.
 */
gboolean g_settings_schema_key_is_boolean(const GSettingsSchema *schema,
                                           const char *key);

/*
 * Return TRUE if `key` is declared as a string/array-of-string key in `schema`
 * for the purposes of this shim. The shim currently treats strings and
 * "as" arrays uniformly as string-valued settings.
 */
gboolean g_settings_schema_key_is_string(const GSettingsSchema *schema,
                                          const char *key);

/*
 * Scan /usr/share/glib-2.0/schemas/*.xml and populate the internal schema
 * database. Safe to call multiple times; the first call does the work, later
 * calls are no-ops.
 *
 * Must be called once by the shim before any GSettings object is created for
 * marco, otherwise g_settings_schema_list_keys() returns an empty list and
 * workspace_names[] remains uninitialised.
 */
void g_settings_schema_scan_all(void);

/*
 * Free a GSList returned by g_settings_schema_list_keys(). data pointers are
 * assumed to be heap-allocated strings and are freed individually.
 */
void g_slist_free_full(GSList *list, GDestroyNotify destroy);

#endif
