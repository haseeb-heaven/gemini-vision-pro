/* ReUnix project code; not part of original Research Unix V7. */
/*
 * True Unix GLib 2.0 / GObject / GIO core runtime library.
 */

#include <glib.h>
#include <glib-object.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>

#define MAX_GLIB_SOURCES 32

struct g_source_entry {
    int used;
    guint id;
    guint interval_ms;
    guint elapsed_ms;
    GSourceFunc fn;
    gpointer data;
};

struct _GMainContext {
    struct g_source_entry sources[MAX_GLIB_SOURCES];
    guint next_id;
};

struct _GMainLoop {
    GMainContext *ctx;
    gboolean running;
};

static GMainContext default_ctx;

gpointer g_malloc(gsize n_bytes)
{
    return (n_bytes > 0) ? malloc(n_bytes) : NULL;
}

gpointer g_malloc0(gsize n_bytes)
{
    return (n_bytes > 0) ? calloc(1, n_bytes) : NULL;
}

gpointer g_realloc(gpointer mem, gsize n_bytes)
{
    return realloc(mem, n_bytes);
}

void g_free(gpointer mem)
{
    free(mem);
}

gchar *g_strdup(const gchar *str)
{
    gsize len;
    gchar *out;
    if (str == NULL)
        return NULL;
    len = strlen(str);
    out = (gchar *)malloc(len + 1U);
    if (out != NULL)
        memcpy(out, str, len + 1U);
    return out;
}

gchar *g_strndup(const gchar *str, gsize n)
{
    gsize len = 0;
    gchar *out;
    if (str == NULL)
        return NULL;
    while (len < n && str[len] != '\0')
        len++;
    out = (gchar *)malloc(len + 1U);
    if (out != NULL) {
        memcpy(out, str, len);
        out[len] = '\0';
    }
    return out;
}

GString *g_string_new(const gchar *init)
{
    GString *s = (GString *)malloc(sizeof(GString));
    gsize len = (init != NULL) ? strlen(init) : 0U;
    gsize cap = len + 32U;
    if (s == NULL)
        return NULL;
    s->str = (gchar *)malloc(cap);
    if (s->str == NULL) {
        free(s);
        return NULL;
    }
    if (len > 0U)
        memcpy(s->str, init, len);
    s->str[len] = '\0';
    s->len = len;
    s->allocated_len = cap;
    return s;
}

GString *g_string_append(GString *string, const gchar *val)
{
    gsize add;
    if (string == NULL || val == NULL)
        return string;
    add = strlen(val);
    if (string->len + add + 1U > string->allocated_len) {
        gsize new_cap = (string->len + add + 32U) * 2U;
        gchar *buf = (gchar *)realloc(string->str, new_cap);
        if (buf == NULL)
            return string;
        string->str = buf;
        string->allocated_len = new_cap;
    }
    memcpy(string->str + string->len, val, add + 1U);
    string->len += add;
    return string;
}

gchar *g_string_free(GString *string, gboolean free_segment)
{
    gchar *ret;
    if (string == NULL)
        return NULL;
    ret = string->str;
    if (free_segment) {
        free(ret);
        ret = NULL;
    }
    free(string);
    return ret;
}

GList *g_list_append(GList *list, gpointer data)
{
    GList *node = (GList *)calloc(1, sizeof(GList));
    GList *cur;
    if (node == NULL)
        return list;
    node->data = data;
    if (list == NULL)
        return node;
    cur = list;
    while (cur->next != NULL)
        cur = cur->next;
    cur->next = node;
    node->prev = cur;
    return list;
}

guint g_list_length(GList *list)
{
    guint n = 0;
    while (list != NULL) {
        n++;
        list = list->next;
    }
    return n;
}

void g_list_free(GList *list)
{
    while (list != NULL) {
        GList *next = list->next;
        free(list);
        list = next;
    }
}

GError *g_error_new_literal(guint32 domain, gint code, const gchar *message)
{
    GError *err = (GError *)malloc(sizeof(GError));
    if (err == NULL)
        return NULL;
    err->domain = domain;
    err->code = code;
    err->message = g_strdup(message);
    return err;
}

void g_error_free(GError *error)
{
    if (error == NULL)
        return;
    free(error->message);
    free(error);
}

/* ---- GObject type system ---- */

#define G_MAX_TYPES 128
#define G_MAX_SIGNALS 128
#define G_MAX_HANDLERS 512

struct g_type_entry {
    int used;
    GType id;
    GType parent;
    const gchar *name;
    gsize instance_size;
    gsize class_size;
    gsize private_size;
    void (*class_init)(gpointer);
    void (*instance_init)(gpointer);
    gpointer klass;
};

static struct g_type_entry g_type_entries[G_MAX_TYPES];
static GType g_next_type_id = 2;

static GObjectClass g_object_base_class = {
    G_TYPE_OBJECT, NULL, NULL, NULL, NULL, 0, NULL, NULL
};

static struct g_type_entry *type_entry(GType type)
{
    if (type == 0 || type >= G_MAX_TYPES || !g_type_entries[type].used)
        return NULL;
    return &g_type_entries[type];
}

GType g_object_get_type(void)
{
    return G_TYPE_OBJECT;
}

GType g_type_register_static(GType parent_type, const gchar *type_name,
                             const GTypeInfo *info, guint flags)
{
    GType id = g_next_type_id++;
    struct g_type_entry *e;

    (void)flags;
    if (id >= G_MAX_TYPES || info == NULL)
        return G_TYPE_NONE;
    e = &g_type_entries[id];
    e->used = 1;
    e->id = id;
    e->parent = parent_type;
    e->name = type_name;
    e->instance_size = info->instance_size;
    e->class_size = info->class_size;
    e->private_size = info->private_size;
    e->class_init = info->class_init;
    e->instance_init = info->instance_init;
    return id;
}

gpointer g_type_class_ref(GType type)
{
    struct g_type_entry *e;
    gsize size;

    if (type == G_TYPE_OBJECT)
        return &g_object_base_class;
    e = type_entry(type);
    if (e == NULL)
        return NULL;
    if (e->klass == NULL) {
        size = e->class_size < sizeof(GObjectClass) ? sizeof(GObjectClass) : e->class_size;
        e->klass = calloc(1, size);
        if (e->klass == NULL)
            return NULL;
        G_OBJECT_CLASS(e->klass)->g_type = type;
        if (e->class_init != NULL)
            e->class_init(e->klass);
    }
    return e->klass;
}

gpointer g_type_class_peek_parent(gpointer klass)
{
    GType type;
    struct g_type_entry *e;

    if (klass == NULL)
        return NULL;
    type = G_OBJECT_CLASS(klass)->g_type;
    e = type_entry(type);
    if (e == NULL)
        return NULL;
    return g_type_class_ref(e->parent);
}

gboolean g_type_is_a(GType type, GType is_a_type)
{
    while (type != G_TYPE_NONE) {
        struct g_type_entry *e;
        if (type == is_a_type)
            return TRUE;
        if (type == G_TYPE_OBJECT)
            break;
        e = type_entry(type);
        if (e == NULL)
            break;
        type = e->parent;
    }
    return is_a_type == G_TYPE_OBJECT;
}

/* ---- object data ---- */

static GHashTable *qdata_map = NULL;

static GHashTable *object_qdata(GObject *object, gboolean create)
{
    GHashTable *data;

    if (qdata_map == NULL) {
        if (!create)
            return NULL;
        qdata_map = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, NULL);
    }
    data = g_hash_table_lookup(qdata_map, object);
    if (data == NULL && create) {
        data = g_hash_table_new_full(g_str_hash, g_str_equal, free, NULL);
        g_hash_table_insert(qdata_map, object, data);
    }
    return data;
}

gpointer g_object_get_data(GObject *object, const gchar *key)
{
    GHashTable *data = object_qdata(object, FALSE);
    return data != NULL ? g_hash_table_lookup(data, key) : NULL;
}

void g_object_set_data(GObject *object, const gchar *key, gpointer data)
{
    GHashTable *table = object_qdata(object, TRUE);
    if (table != NULL)
        g_hash_table_insert(table, g_strdup(key), data);
}

void g_object_set_data_full(GObject *object, const gchar *key, gpointer data,
                            GDestroyNotify destroy)
{
    (void)destroy; /* per-entry destroy notify is not modeled yet */
    g_object_set_data(object, key, data);
}

gpointer g_object_ref(gpointer object)
{
    GObject *obj = (GObject *)object;
    if (obj != NULL)
        obj->ref_count++;
    return object;
}

void g_object_unref(gpointer object)
{
    GObject *obj = (GObject *)object;
    GObjectClass *klass;
    GHashTable *data;

    if (obj == NULL || obj->ref_count == 0)
        return;
    obj->ref_count--;
    if (obj->ref_count > 0)
        return;
    klass = (GObjectClass *)g_type_class_ref(obj->g_type);
    if (klass != NULL && klass->finalize != NULL)
        klass->finalize(obj);
    g_signal_handlers_disconnect_all(obj);
    data = object_qdata(obj, FALSE);
    if (data != NULL) {
        g_hash_table_destroy(data);
        g_hash_table_remove(qdata_map, obj);
    }
    free(obj);
}

/* ---- properties ---- */

static GParamSpec *class_find_property(GObjectClass *klass, const gchar *name)
{
    guint i;
    for (i = 0; i < klass->n_properties; i++) {
        if (klass->properties[i] != NULL && strcmp(klass->properties[i]->name, name) == 0)
            return klass->properties[i];
    }
    return NULL;
}

static guint class_property_id(GObjectClass *klass, GParamSpec *pspec)
{
    guint i;
    for (i = 0; i < klass->n_properties; i++) {
        if (klass->properties[i] == pspec)
            return i + 1;
    }
    return 0;
}

static GParamSpec *param_spec_new(const gchar *name, GType type, guint flags)
{
    GParamSpec *pspec = (GParamSpec *)calloc(1, sizeof(GParamSpec));
    if (pspec != NULL) {
        pspec->name = name;
        pspec->value_type = type;
        pspec->flags = flags;
    }
    return pspec;
}

GParamSpec *g_param_spec_string(const gchar *name, const gchar *nick,
                                const gchar *blurb, const gchar *default_value,
                                guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_STRING, flags);
    (void)nick;
    (void)blurb;
    if (pspec != NULL)
        pspec->dflt.s = default_value;
    return pspec;
}

GParamSpec *g_param_spec_int(const gchar *name, const gchar *nick,
                             const gchar *blurb, gint min, gint max,
                             gint default_value, guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_INT, flags);
    (void)nick;
    (void)blurb;
    (void)min;
    (void)max;
    if (pspec != NULL)
        pspec->dflt.i = default_value;
    return pspec;
}

GParamSpec *g_param_spec_uint(const gchar *name, const gchar *nick,
                              const gchar *blurb, guint min, guint max,
                              guint default_value, guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_UINT, flags);
    (void)nick;
    (void)blurb;
    (void)min;
    (void)max;
    if (pspec != NULL)
        pspec->dflt.u = default_value;
    return pspec;
}

GParamSpec *g_param_spec_boolean(const gchar *name, const gchar *nick,
                                 const gchar *blurb, gboolean default_value,
                                 guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_BOOLEAN, flags);
    (void)nick;
    (void)blurb;
    if (pspec != NULL)
        pspec->dflt.b = default_value;
    return pspec;
}

GParamSpec *g_param_spec_object(const gchar *name, const gchar *nick,
                                const gchar *blurb, GType object_type,
                                guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_OBJECT, flags);
    (void)nick;
    (void)blurb;
    (void)object_type;
    return pspec;
}

GParamSpec *g_param_spec_boxed(const gchar *name, const gchar *nick,
                               const gchar *blurb, GType boxed_type,
                               guint flags)
{
    GParamSpec *pspec = param_spec_new(name, G_TYPE_BOXED, flags);
    (void)nick;
    (void)blurb;
    (void)boxed_type;
    return pspec;
}

void g_object_class_install_property(GObjectClass *oclass, guint property_id,
                                     GParamSpec *pspec)
{
    guint idx = property_id > 0 ? property_id - 1U : 0U;
    guint j;

    if (oclass == NULL || pspec == NULL)
        return;
    if (idx >= oclass->n_properties) {
        GParamSpec **grown = (GParamSpec **)realloc(oclass->properties,
                                                   (idx + 1U) * sizeof(GParamSpec *));
        if (grown == NULL)
            return;
        for (j = oclass->n_properties; j <= idx; j++)
            grown[j] = NULL;
        oclass->properties = grown;
        oclass->n_properties = idx + 1U;
    }
    oclass->properties[idx] = pspec;
}

static void value_from_va(GValue *value, GParamSpec *pspec, va_list *args)
{
    value->g_type = pspec->value_type;
    switch (pspec->value_type) {
    case G_TYPE_STRING:  value->data.v_pointer = va_arg(*args, gchar *); break;
    case G_TYPE_INT:     value->data.v_int = va_arg(*args, gint); break;
    case G_TYPE_UINT:    value->data.v_uint = va_arg(*args, guint); break;
    case G_TYPE_BOOLEAN: value->data.v_bool = va_arg(*args, gboolean); break;
    case G_TYPE_DOUBLE:  value->data.v_double = va_arg(*args, gdouble); break;
    default:             value->data.v_pointer = va_arg(*args, gpointer); break;
    }
}

static void object_set_property_value(GObject *obj, GObjectClass *klass,
                                      GParamSpec *pspec, const GValue *value)
{
    if (klass->set_property != NULL) {
        klass->set_property(obj, class_property_id(klass, pspec), value, pspec);
        return;
    }
    {
        GValue *boxed = (GValue *)g_malloc0(sizeof(GValue));
        if (boxed != NULL) {
            *boxed = *value;
            g_object_set_data_full(obj, pspec->name, boxed, NULL);
        }
    }
}

gpointer g_object_new(GType type, const gchar *first_property_name, ...)
{
    gpointer object;
    va_list args;

    va_start(args, first_property_name);
    object = g_object_new_valist(type, first_property_name, args);
    va_end(args);
    return object;
}

gpointer g_object_new_valist(GType type, const gchar *first_property_name, va_list var_args)
{
    struct g_type_entry *e;
    GObject *obj;
    GObjectClass *klass;
    gsize total;

    if (type == G_TYPE_OBJECT) {
        obj = (GObject *)calloc(1, sizeof(GObject));
        if (obj == NULL)
            return NULL;
        obj->g_type = G_TYPE_OBJECT;
        obj->ref_count = 1;
        return obj;
    }
    e = type_entry(type);
    if (e == NULL)
        return NULL;
    klass = (GObjectClass *)g_type_class_ref(type);
    total = e->instance_size + e->private_size;
    obj = (GObject *)calloc(1, total);
    if (obj == NULL)
        return NULL;
    obj->g_type = type;
    obj->ref_count = 1;
    if (e->instance_init != NULL)
        e->instance_init(obj);
    if (first_property_name != NULL) {
        va_list args;
        const gchar *name = first_property_name;
        va_copy(args, var_args);
        while (name != NULL) {
            GParamSpec *pspec = class_find_property(klass, name);
            if (pspec != NULL) {
                GValue value = { 0, { 0 } };
                value_from_va(&value, pspec, &args);
                object_set_property_value(obj, klass, pspec, &value);
            }
            name = va_arg(args, const gchar *);
        }
        va_end(args);
    }
    return obj;
}

void g_object_set(gpointer object, const gchar *first_property_name, ...)
{
    GObject *obj = (GObject *)object;
    GObjectClass *klass;
    va_list args;
    const gchar *name;

    if (obj == NULL || first_property_name == NULL)
        return;
    klass = (GObjectClass *)g_type_class_ref(obj->g_type);
    va_start(args, first_property_name);
    name = first_property_name;
    while (name != NULL) {
        GParamSpec *pspec = class_find_property(klass, name);
        if (pspec != NULL) {
            GValue value = { 0, { 0 } };
            value_from_va(&value, pspec, &args);
            object_set_property_value(obj, klass, pspec, &value);
        }
        name = va_arg(args, const gchar *);
    }
    va_end(args);
}

void g_object_get(gpointer object, const gchar *first_property_name, ...)
{
    GObject *obj = (GObject *)object;
    GObjectClass *klass;
    va_list args;
    const gchar *name;

    if (obj == NULL || first_property_name == NULL)
        return;
    klass = (GObjectClass *)g_type_class_ref(obj->g_type);
    va_start(args, first_property_name);
    name = first_property_name;
    while (name != NULL) {
        GParamSpec *pspec = class_find_property(klass, name);
        gpointer out = va_arg(args, gpointer);
        if (pspec != NULL && out != NULL) {
            GValue value = { 0, { 0 } };
            if (klass->get_property != NULL) {
                klass->get_property(obj, class_property_id(klass, pspec), &value, pspec);
            } else {
                GValue *stored = (GValue *)g_object_get_data(obj, name);
                if (stored != NULL)
                    value = *stored;
                else
                    value.g_type = pspec->value_type;
            }
            switch (pspec->value_type) {
            case G_TYPE_STRING:  *(gchar **)out = g_strdup(g_value_get_string(&value)); break;
            case G_TYPE_INT:     *(gint *)out = g_value_get_int(&value); break;
            case G_TYPE_UINT:    *(guint *)out = g_value_get_uint(&value); break;
            case G_TYPE_BOOLEAN: *(gboolean *)out = g_value_get_boolean(&value); break;
            default:             *(gpointer *)out = g_value_get_object(&value); break;
            }
        }
        name = va_arg(args, const gchar *);
    }
    va_end(args);
}

void g_object_freeze_notify(GObject *object) { (void)object; }
void g_object_thaw_notify(GObject *object) { (void)object; }

/* ---- GValue ---- */

GValue *g_value_init(GValue *value, GType g_type)
{
    if (value != NULL) {
        value->g_type = g_type;
        memset(&value->data, 0, sizeof(value->data));
    }
    return value;
}

void g_value_unset(GValue *value)
{
    if (value != NULL)
        value->g_type = G_TYPE_NONE;
}

void g_value_set_string(GValue *value, const gchar *v) { value->g_type = G_TYPE_STRING; value->data.v_pointer = (gpointer)v; }
void g_value_set_int(GValue *value, gint v) { value->g_type = G_TYPE_INT; value->data.v_int = v; }
void g_value_set_uint(GValue *value, guint v) { value->g_type = G_TYPE_UINT; value->data.v_uint = v; }
void g_value_set_boolean(GValue *value, gboolean v) { value->g_type = G_TYPE_BOOLEAN; value->data.v_bool = v; }
void g_value_set_object(GValue *value, gpointer v) { value->g_type = G_TYPE_OBJECT; value->data.v_pointer = v; }
void g_value_set_boxed(GValue *value, gpointer v) { value->g_type = G_TYPE_BOXED; value->data.v_pointer = v; }

const gchar *g_value_get_string(const GValue *value)
{
    return (value != NULL && value->g_type == G_TYPE_STRING) ? (const gchar *)value->data.v_pointer : NULL;
}

gint g_value_get_int(const GValue *value)
{
    return (value != NULL && value->g_type == G_TYPE_INT) ? value->data.v_int : 0;
}

guint g_value_get_uint(const GValue *value)
{
    return (value != NULL && value->g_type == G_TYPE_UINT) ? value->data.v_uint : 0U;
}

gboolean g_value_get_boolean(const GValue *value)
{
    return (value != NULL && value->g_type == G_TYPE_BOOLEAN) ? value->data.v_bool : FALSE;
}

gpointer g_value_get_object(const GValue *value)
{
    return (value != NULL) ? value->data.v_pointer : NULL;
}

gpointer g_value_get_boxed(const GValue *value)
{
    return (value != NULL) ? value->data.v_pointer : NULL;
}

gpointer g_value_dup_object(const GValue *value)
{
    gpointer obj = g_value_get_object(value);
    return g_object_ref(obj);
}

/* ---- signals ---- */

struct g_signal_spec {
    int used;
    guint id;
    gchar name[64];
    GType itype;
    GType return_type;
    guint n_params;
    GType param_types[8];
};

struct g_handler_entry {
    int used;
    gulong id;
    gpointer instance;
    guint signal_id;
    gchar detailed[64];
    gpointer callback;
    gpointer data;
};

static struct g_signal_spec g_signals[G_MAX_SIGNALS];
static struct g_handler_entry g_handlers[G_MAX_HANDLERS];
static guint g_next_signal_id = 1;
static gulong g_next_handler_id = 1;

static struct g_signal_spec *signal_spec_by_id(guint id)
{
    int i;
    if (id == 0)
        return NULL;
    for (i = 0; i < G_MAX_SIGNALS; i++) {
        if (g_signals[i].used && g_signals[i].id == id)
            return &g_signals[i];
    }
    return NULL;
}

static struct g_signal_spec *signal_spec_by_name(const gchar *name)
{
    gsize len;
    int i;
    if (name == NULL)
        return NULL;
    len = 0;
    while (name[len] != '\0' && name[len] != ':')
        len++;
    for (i = 0; i < G_MAX_SIGNALS; i++) {
        if (g_signals[i].used && strlen(g_signals[i].name) == len &&
            strncmp(g_signals[i].name, name, len) == 0)
            return &g_signals[i];
    }
    return NULL;
}

guint g_signal_new(const gchar *signal_name, GType itype, guint signal_flags,
                   guint class_offset, gpointer accumulator, gpointer accu_data,
                   gpointer c_marshaller, GType return_type, guint n_params, ...)
{
    guint slot;
    guint i;
    va_list args;

    (void)signal_flags;
    (void)class_offset;
    (void)accumulator;
    (void)accu_data;
    (void)c_marshaller;
    for (slot = 0; slot < G_MAX_SIGNALS; slot++) {
        if (!g_signals[slot].used)
            break;
    }
    if (slot == G_MAX_SIGNALS)
        return 0;
    g_signals[slot].used = 1;
    g_signals[slot].id = g_next_signal_id++;
    g_strlcpy(g_signals[slot].name, signal_name, sizeof(g_signals[slot].name));
    g_signals[slot].itype = itype;
    g_signals[slot].return_type = return_type;
    g_signals[slot].n_params = n_params > 8U ? 8U : n_params;
    va_start(args, n_params);
    for (i = 0; i < g_signals[slot].n_params; i++)
        g_signals[slot].param_types[i] = va_arg(args, GType);
    va_end(args);
    return g_signals[slot].id;
}

gulong g_signal_connect(gpointer instance, const gchar *detailed_signal,
                        GCallback c_handler, gpointer data)
{
    return g_signal_connect_data(instance, detailed_signal, c_handler, data, NULL, 0);
}

gulong g_signal_connect_data(gpointer instance, const gchar *detailed_signal,
                             GCallback c_handler, gpointer data,
                             GClosureNotify destroy_data, guint connect_flags)
{
    struct g_signal_spec *spec = signal_spec_by_name(detailed_signal);
    gulong id;
    int slot;

    (void)destroy_data;
    (void)connect_flags;
    if (instance == NULL || spec == NULL || c_handler == NULL)
        return 0;
    for (slot = 0; slot < G_MAX_HANDLERS; slot++) {
        if (!g_handlers[slot].used)
            break;
    }
    if (slot == G_MAX_HANDLERS)
        return 0;
    id = g_next_handler_id++;
    g_handlers[slot].used = 1;
    g_handlers[slot].id = id;
    g_handlers[slot].instance = instance;
    g_handlers[slot].signal_id = spec->id;
    g_strlcpy(g_handlers[slot].detailed, detailed_signal, sizeof(g_handlers[slot].detailed));
    g_handlers[slot].callback = (gpointer)c_handler;
    g_handlers[slot].data = data;
    return id;
}

static void signal_emit_valist(gpointer instance, guint signal_id, guint detail, va_list args)
{
    struct g_signal_spec *spec = signal_spec_by_id(signal_id);
    int h;

    (void)detail;
    if (instance == NULL || spec == NULL)
        return;
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        va_list copy;
        long a[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        guint i;

        if (!g_handlers[h].used || g_handlers[h].instance != instance ||
            g_handlers[h].signal_id != signal_id)
            continue;
        va_copy(copy, args);
        for (i = 0; i < spec->n_params; i++) {
            switch (spec->param_types[i]) {
            case G_TYPE_INT:     a[i] = va_arg(copy, gint); break;
            case G_TYPE_UINT:    a[i] = (long)va_arg(copy, guint); break;
            case G_TYPE_BOOLEAN: a[i] = va_arg(copy, gboolean); break;
            case G_TYPE_DOUBLE:  (void)va_arg(copy, gdouble); a[i] = 0; break;
            default:             a[i] = (long)va_arg(copy, gpointer); break;
            }
        }
        va_end(copy);
        switch (spec->n_params) {
        case 0:
            ((void (*)(gpointer, gpointer))g_handlers[h].callback)(instance, g_handlers[h].data);
            break;
        case 1:
            ((void (*)(gpointer, long, gpointer))g_handlers[h].callback)(instance, a[0], g_handlers[h].data);
            break;
        case 2:
            ((void (*)(gpointer, long, long, gpointer))g_handlers[h].callback)(instance, a[0], a[1], g_handlers[h].data);
            break;
        case 3:
            ((void (*)(gpointer, long, long, long, gpointer))g_handlers[h].callback)(instance, a[0], a[1], a[2], g_handlers[h].data);
            break;
        case 4:
            ((void (*)(gpointer, long, long, long, long, gpointer))g_handlers[h].callback)(instance, a[0], a[1], a[2], a[3], g_handlers[h].data);
            break;
        default:
            break;
        }
    }
}

void g_signal_emit(gpointer instance, guint signal_id, guint detail, ...)
{
    va_list args;
    va_start(args, detail);
    signal_emit_valist(instance, signal_id, detail, args);
    va_end(args);
}

void g_signal_emit_by_name(gpointer instance, const gchar *detailed_signal, ...)
{
    struct g_signal_spec *spec = signal_spec_by_name(detailed_signal);
    va_list args;

    if (spec == NULL)
        return;
    va_start(args, detailed_signal);
    signal_emit_valist(instance, spec->id, 0, args);
    va_end(args);
}

void g_signal_handlers_disconnect_by_func(gpointer instance, gpointer func, gpointer data)
{
    int h;
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        if (g_handlers[h].used && g_handlers[h].instance == instance &&
            g_handlers[h].callback == func && g_handlers[h].data == data)
            g_handlers[h].used = 0;
    }
}

void g_signal_handlers_disconnect_by_data(gpointer instance, gpointer data)
{
    int h;
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        if (g_handlers[h].used && g_handlers[h].instance == instance &&
            g_handlers[h].data == data)
            g_handlers[h].used = 0;
    }
}

void g_signal_handler_disconnect(gpointer instance, gulong handler_id)
{
    int h;
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        if (g_handlers[h].used && g_handlers[h].instance == instance &&
            g_handlers[h].id == handler_id)
            g_handlers[h].used = 0;
    }
}

void g_signal_handlers_disconnect_all(gpointer instance)
{
    int h;
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        if (g_handlers[h].used && g_handlers[h].instance == instance)
            g_handlers[h].used = 0;
    }
}

static void notify_object(GObject *object, GParamSpec *pspec)
{
    int h;
    gchar detailed[64];

    g_strlcpy(detailed, "notify::", sizeof(detailed));
    g_strlcat(detailed, pspec->name, sizeof(detailed));
    for (h = 0; h < G_MAX_HANDLERS; h++) {
        if (!g_handlers[h].used || g_handlers[h].instance != object)
            continue;
        if (strcmp(g_handlers[h].detailed, "notify") == 0 ||
            strcmp(g_handlers[h].detailed, detailed) == 0) {
            ((void (*)(gpointer, gpointer, gpointer))g_handlers[h].callback)(
                object, pspec, g_handlers[h].data);
        }
    }
}

void g_object_notify(GObject *object, const gchar *property_name)
{
    GObjectClass *klass;
    GParamSpec *pspec;

    if (object == NULL || property_name == NULL)
        return;
    klass = (GObjectClass *)g_type_class_ref(G_TYPE_FROM_INSTANCE(object));
    pspec = class_find_property(klass, property_name);
    if (pspec != NULL)
        notify_object(object, pspec);
}

GMainContext *g_main_context_default(void)
{
    if (default_ctx.next_id == 0)
        default_ctx.next_id = 1U;
    return &default_ctx;
}

GMainLoop *g_main_loop_new(GMainContext *context, gboolean is_running)
{
    GMainLoop *loop = (GMainLoop *)malloc(sizeof(GMainLoop));
    if (loop == NULL)
        return NULL;
    loop->ctx = context ? context : g_main_context_default();
    loop->running = is_running;
    return loop;
}

static guint add_source(guint interval_ms, GSourceFunc fn, gpointer data)
{
    GMainContext *ctx = g_main_context_default();
    int i;
    for (i = 0; i < MAX_GLIB_SOURCES; i++) {
        if (!ctx->sources[i].used) {
            ctx->sources[i].used = 1;
            ctx->sources[i].id = ctx->next_id++;
            ctx->sources[i].interval_ms = interval_ms;
            ctx->sources[i].elapsed_ms = 0;
            ctx->sources[i].fn = fn;
            ctx->sources[i].data = data;
            return ctx->sources[i].id;
        }
    }
    return 0;
}

guint g_timeout_add(guint interval_ms, GSourceFunc function, gpointer data)
{
    return add_source(interval_ms, function, data);
}

guint g_idle_add(GSourceFunc function, gpointer data)
{
    return add_source(0U, function, data);
}

void g_main_loop_run(GMainLoop *loop)
{
    if (loop == NULL)
        return;
    loop->running = TRUE;
    while (loop->running) {
        int i;
        int had_idle = 0;
        for (i = 0; i < MAX_GLIB_SOURCES && loop->running; i++) {
            struct g_source_entry *s = &loop->ctx->sources[i];
            if (!s->used || s->fn == NULL)
                continue;
            if (s->interval_ms == 0 || s->elapsed_ms >= s->interval_ms) {
                gboolean keep = s->fn(s->data);
                if (!keep)
                    s->used = 0;
                else
                    s->elapsed_ms = 0;
                if (s->interval_ms == 0)
                    had_idle = 1;
            }
        }
        if (!loop->running)
            break;
        if (!had_idle) {
            poll(NULL, 0, 20);
            for (i = 0; i < MAX_GLIB_SOURCES; i++) {
                if (loop->ctx->sources[i].used && loop->ctx->sources[i].interval_ms > 0)
                    loop->ctx->sources[i].elapsed_ms += 20U;
            }
        }
    }
}

void g_main_loop_quit(GMainLoop *loop)
{
    if (loop != NULL)
        loop->running = FALSE;
}

void g_main_loop_unref(GMainLoop *loop)
{
    free(loop);
}

/* ---- extended True Unix GLib subset ---- */

#include <stdarg.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>

void g_assertion_failed(const gchar *expr)
{
    fprintf(stderr, "GLib assertion failed: %s\n", expr);
    exit(1);
}

void g_autofree_cleanup(gchar **p)
{
    if (p != NULL && *p != NULL) {
        free(*p);
        *p = NULL;
    }
}

/* ---- GList / GSList ---- */

GList *g_list_prepend(GList *list, gpointer data)
{
    GList *node = (GList *)calloc(1, sizeof(GList));
    if (node == NULL)
        return list;
    node->data = data;
    node->next = list;
    if (list != NULL)
        list->prev = node;
    return node;
}

GList *g_list_last(GList *list)
{
    if (list == NULL)
        return NULL;
    while (list->next != NULL)
        list = list->next;
    return list;
}

GList *g_list_copy(GList *list)
{
    GList *out = NULL;
    for (; list != NULL; list = list->next)
        out = g_list_append(out, list->data);
    return out;
}

GList *g_list_reverse(GList *list)
{
    GList *cur = list;
    GList *out = NULL;
    while (cur != NULL) {
        GList *next = cur->next;
        cur->next = out;
        cur->prev = NULL;
        if (out != NULL)
            out->prev = cur;
        out = cur;
        cur = next;
    }
    return out;
}

GList *g_list_remove(GList *list, gconstpointer data)
{
    GList *cur = list;
    while (cur != NULL && cur->data != data)
        cur = cur->next;
    if (cur == NULL)
        return list;
    return g_list_delete_link(list, cur);
}

GList *g_list_delete_link(GList *list, GList *link_)
{
    if (link_ == NULL)
        return list;
    if (link_->prev != NULL)
        link_->prev->next = link_->next;
    else
        list = link_->next;
    if (link_->next != NULL)
        link_->next->prev = link_->prev;
    free(link_);
    return list;
}

GList *g_list_find_custom(GList *list, gconstpointer data, GCompareFunc func)
{
    for (; list != NULL; list = list->next) {
        if (func(list->data, data) == 0)
            return list;
    }
    return NULL;
}

void g_list_free_full(GList *list, GDestroyNotify free_func)
{
    while (list != NULL) {
        GList *next = list->next;
        if (free_func != NULL)
            free_func(list->data);
        free(list);
        list = next;
    }
}

GSList *g_slist_append(GSList *list, gpointer data)
{
    GSList *node = (GSList *)calloc(1, sizeof(GSList));
    GSList *cur;
    if (node == NULL)
        return list;
    node->data = data;
    if (list == NULL)
        return node;
    cur = list;
    while (cur->next != NULL)
        cur = cur->next;
    cur->next = node;
    return list;
}

GSList *g_slist_prepend(GSList *list, gpointer data)
{
    GSList *node = (GSList *)calloc(1, sizeof(GSList));
    if (node == NULL)
        return list;
    node->data = data;
    node->next = list;
    return node;
}

GSList *g_slist_reverse(GSList *list)
{
    GSList *out = NULL;
    while (list != NULL) {
        GSList *next = list->next;
        list->next = out;
        out = list;
        list = next;
    }
    return out;
}

GSList *g_slist_remove(GSList *list, gconstpointer data)
{
    GSList *cur = list;
    GSList *prev = NULL;
    while (cur != NULL && cur->data != data) {
        prev = cur;
        cur = cur->next;
    }
    if (cur == NULL)
        return list;
    if (prev != NULL)
        prev->next = cur->next;
    else
        list = cur->next;
    free(cur);
    return list;
}

guint g_slist_length(GSList *list)
{
    guint n = 0;
    while (list != NULL) {
        n++;
        list = list->next;
    }
    return n;
}

void g_slist_free(GSList *list)
{
    while (list != NULL) {
        GSList *next = list->next;
        free(list);
        list = next;
    }
}

void g_slist_free_full(GSList *list, GDestroyNotify free_func)
{
    while (list != NULL) {
        GSList *next = list->next;
        if (free_func != NULL)
            free_func(list->data);
        free(list);
        list = next;
    }
}

/* ---- GPtrArray ---- */

GPtrArray *g_ptr_array_new(void)
{
    return g_ptr_array_new_with_free_func(NULL);
}

GPtrArray *g_ptr_array_new_with_free_func(GDestroyNotify element_free_func)
{
    GPtrArray *array = (GPtrArray *)calloc(1, sizeof(GPtrArray));
    if (array == NULL)
        return NULL;
    array->capacity = 8U;
    array->pdata = (gpointer *)calloc(array->capacity, sizeof(gpointer));
    array->element_free_func = element_free_func;
    if (array->pdata == NULL) {
        free(array);
        return NULL;
    }
    return array;
}

void g_ptr_array_add(GPtrArray *array, gpointer data)
{
    if (array == NULL)
        return;
    if (array->len == array->capacity) {
        guint new_cap = array->capacity * 2U;
        gpointer *grown = (gpointer *)realloc(array->pdata, new_cap * sizeof(gpointer));
        if (grown == NULL)
            return;
        array->pdata = grown;
        array->capacity = new_cap;
    }
    array->pdata[array->len++] = data;
}

gboolean g_ptr_array_remove(GPtrArray *array, gpointer data)
{
    guint i;
    if (array == NULL)
        return FALSE;
    for (i = 0; i < array->len; i++) {
        if (array->pdata[i] == data) {
            if (array->element_free_func != NULL)
                array->element_free_func(data);
            memmove(&array->pdata[i], &array->pdata[i + 1],
                    (array->len - i - 1U) * sizeof(gpointer));
            array->len--;
            return TRUE;
        }
    }
    return FALSE;
}

gpointer g_ptr_array_free(GPtrArray *array, gboolean free_seg)
{
    gpointer *pdata = NULL;
    guint i;
    if (array == NULL)
        return NULL;
    if (free_seg) {
        for (i = 0; i < array->len; i++) {
            if (array->element_free_func != NULL)
                array->element_free_func(array->pdata[i]);
        }
        free(array->pdata);
    } else {
        pdata = array->pdata;
    }
    free(array);
    return pdata;
}

/* ---- GArray ---- */

GArray *g_array_new(gboolean zero_terminated, gboolean clear, guint element_size)
{
    GArray *array = (GArray *)calloc(1, sizeof(GArray));
    (void)zero_terminated;
    (void)clear;
    if (array == NULL)
        return NULL;
    array->elem_size = element_size;
    return array;
}

GArray *g_array_append_vals(GArray *array, gconstpointer data, guint len)
{
    if (array == NULL || len == 0)
        return array;
    {
        gchar *grown = (gchar *)realloc(array->data,
                                        (gsize)(array->len + len) * array->elem_size);
        if (grown == NULL)
            return array;
        array->data = grown;
        memcpy(array->data + (gsize)array->len * array->elem_size, data,
               (gsize)len * array->elem_size);
        array->len += len;
    }
    return array;
}

GArray *g_array_set_size(GArray *array, guint length)
{
    gchar *grown;
    if (array == NULL)
        return array;
    grown = (gchar *)realloc(array->data, (gsize)length * array->elem_size);
    if (grown == NULL && length > 0)
        return array;
    if (length > array->len)
        memset(grown + (gsize)array->len * array->elem_size, 0,
               (gsize)(length - array->len) * array->elem_size);
    array->data = grown;
    array->len = length;
    return array;
}

gchar *g_array_free(GArray *array, gboolean free_segment)
{
    gchar *ret;
    if (array == NULL)
        return NULL;
    ret = array->data;
    if (free_segment) {
        free(ret);
        ret = NULL;
    }
    free(array);
    return ret;
}

/* ---- GQueue ---- */

GQueue *g_queue_new(void)
{
    return (GQueue *)calloc(1, sizeof(GQueue));
}

void g_queue_push_tail(GQueue *queue, gpointer data)
{
    GList *node;
    if (queue == NULL)
        return;
    node = (GList *)calloc(1, sizeof(GList));
    if (node == NULL)
        return;
    node->data = data;
    node->prev = queue->tail;
    if (queue->tail != NULL)
        queue->tail->next = node;
    else
        queue->head = node;
    queue->tail = node;
    queue->length++;
}

gpointer g_queue_pop_tail(GQueue *queue)
{
    GList *node;
    gpointer data;
    if (queue == NULL || queue->tail == NULL)
        return NULL;
    node = queue->tail;
    data = node->data;
    queue->tail = node->prev;
    if (queue->tail != NULL)
        queue->tail->next = NULL;
    else
        queue->head = NULL;
    queue->length--;
    free(node);
    return data;
}

gpointer g_queue_peek_nth(GQueue *queue, guint n)
{
    GList *cur;
    if (queue == NULL)
        return NULL;
    cur = queue->head;
    while (cur != NULL && n > 0) {
        cur = cur->next;
        n--;
    }
    return cur != NULL ? cur->data : NULL;
}

guint g_queue_get_length(GQueue *queue)
{
    return queue != NULL ? queue->length : 0U;
}

void g_queue_free(GQueue *queue)
{
    if (queue == NULL)
        return;
    g_list_free(queue->head);
    free(queue);
}

void g_queue_free_full(GQueue *queue, GDestroyNotify free_func)
{
    if (queue == NULL)
        return;
    g_list_free_full(queue->head, free_func);
    free(queue);
}

/* ---- GHashTable ---- */

#define G_HASH_BUCKETS 64

struct g_hash_node {
    gpointer key;
    gpointer value;
    struct g_hash_node *next;
};

struct _GHashTable {
    struct g_hash_node *buckets[G_HASH_BUCKETS];
    GHashFunc hash_func;
    GEqualFunc key_equal_func;
    GDestroyNotify key_destroy_func;
    GDestroyNotify value_destroy_func;
    guint size;
};

GHashTable *g_hash_table_new(GHashFunc hash_func, GEqualFunc key_equal_func)
{
    return g_hash_table_new_full(hash_func, key_equal_func, NULL, NULL);
}

GHashTable *g_hash_table_new_full(GHashFunc hash_func, GEqualFunc key_equal_func,
                                  GDestroyNotify key_destroy_func,
                                  GDestroyNotify value_destroy_func)
{
    GHashTable *table = (GHashTable *)calloc(1, sizeof(GHashTable));
    if (table == NULL)
        return NULL;
    table->hash_func = hash_func != NULL ? hash_func : g_direct_hash;
    table->key_equal_func = key_equal_func != NULL ? key_equal_func : g_direct_equal;
    table->key_destroy_func = key_destroy_func;
    table->value_destroy_func = value_destroy_func;
    return table;
}

static guint hash_bucket(GHashTable *table, gconstpointer key)
{
    return table->hash_func(key) % G_HASH_BUCKETS;
}

gpointer g_hash_table_lookup(GHashTable *hash_table, gconstpointer key)
{
    struct g_hash_node *node;
    if (hash_table == NULL)
        return NULL;
    node = hash_table->buckets[hash_bucket(hash_table, key)];
    while (node != NULL) {
        if (hash_table->key_equal_func(node->key, key))
            return node->value;
        node = node->next;
    }
    return NULL;
}

gboolean g_hash_table_contains(GHashTable *hash_table, gconstpointer key)
{
    struct g_hash_node *node;
    if (hash_table == NULL)
        return FALSE;
    node = hash_table->buckets[hash_bucket(hash_table, key)];
    while (node != NULL) {
        if (hash_table->key_equal_func(node->key, key))
            return TRUE;
        node = node->next;
    }
    return FALSE;
}

void g_hash_table_insert(GHashTable *hash_table, gpointer key, gpointer value)
{
    guint bucket;
    struct g_hash_node *node;
    if (hash_table == NULL)
        return;
    bucket = hash_bucket(hash_table, key);
    for (node = hash_table->buckets[bucket]; node != NULL; node = node->next) {
        if (hash_table->key_equal_func(node->key, key)) {
            if (hash_table->value_destroy_func != NULL)
                hash_table->value_destroy_func(node->value);
            node->value = value;
            return;
        }
    }
    node = (struct g_hash_node *)calloc(1, sizeof(*node));
    if (node == NULL)
        return;
    node->key = key;
    node->value = value;
    node->next = hash_table->buckets[bucket];
    hash_table->buckets[bucket] = node;
    hash_table->size++;
}

void g_hash_table_replace(GHashTable *hash_table, gpointer key, gpointer value)
{
    g_hash_table_insert(hash_table, key, value);
}

gboolean g_hash_table_remove(GHashTable *hash_table, gconstpointer key)
{
    guint bucket;
    struct g_hash_node *node;
    struct g_hash_node *prev = NULL;
    if (hash_table == NULL)
        return FALSE;
    bucket = hash_bucket(hash_table, key);
    node = hash_table->buckets[bucket];
    while (node != NULL) {
        if (hash_table->key_equal_func(node->key, key)) {
            if (prev != NULL)
                prev->next = node->next;
            else
                hash_table->buckets[bucket] = node->next;
            if (hash_table->key_destroy_func != NULL)
                hash_table->key_destroy_func(node->key);
            if (hash_table->value_destroy_func != NULL)
                hash_table->value_destroy_func(node->value);
            free(node);
            hash_table->size--;
            return TRUE;
        }
        prev = node;
        node = node->next;
    }
    return FALSE;
}

void g_hash_table_foreach(GHashTable *hash_table, GHFunc func, gpointer user_data)
{
    guint i;
    if (hash_table == NULL || func == NULL)
        return;
    for (i = 0; i < G_HASH_BUCKETS; i++) {
        struct g_hash_node *node = hash_table->buckets[i];
        while (node != NULL) {
            func(node->key, node->value, user_data);
            node = node->next;
        }
    }
}

GList *g_hash_table_get_keys(GHashTable *hash_table)
{
    GList *out = NULL;
    guint i;
    if (hash_table == NULL)
        return NULL;
    for (i = 0; i < G_HASH_BUCKETS; i++) {
        struct g_hash_node *node = hash_table->buckets[i];
        while (node != NULL) {
            out = g_list_prepend(out, node->key);
            node = node->next;
        }
    }
    return out;
}

void g_hash_table_destroy(GHashTable *hash_table)
{
    guint i;
    if (hash_table == NULL)
        return;
    for (i = 0; i < G_HASH_BUCKETS; i++) {
        struct g_hash_node *node = hash_table->buckets[i];
        while (node != NULL) {
            struct g_hash_node *next = node->next;
            if (hash_table->key_destroy_func != NULL)
                hash_table->key_destroy_func(node->key);
            if (hash_table->value_destroy_func != NULL)
                hash_table->value_destroy_func(node->value);
            free(node);
            node = next;
        }
    }
    free(hash_table);
}

guint g_str_hash(gconstpointer v)
{
    const gchar *s = (const gchar *)v;
    guint h = 5381U;
    while (s != NULL && *s != '\0')
        h = ((h << 5) + h) + (guint)(unsigned char)*s++;
    return h;
}

gboolean g_str_equal(gconstpointer v1, gconstpointer v2)
{
    return strcmp((const gchar *)v1, (const gchar *)v2) == 0;
}

guint g_direct_hash(gconstpointer v)
{
    return (guint)(uintptr_t)v;
}

gboolean g_direct_equal(gconstpointer v1, gconstpointer v2)
{
    return v1 == v2;
}

/* ---- GVariant ---- */

struct _GVariant {
    guint ref_count;
    gchar type;
    union {
        gchar *s;
        gint32 i32;
        guint32 u32;
        gboolean b;
    } u;
};

static GVariant *variant_new(gchar type)
{
    GVariant *v = (GVariant *)calloc(1, sizeof(GVariant));
    if (v != NULL) {
        v->ref_count = 1U;
        v->type = type;
    }
    return v;
}

GVariant *g_variant_new_string(const gchar *string)
{
    GVariant *v = variant_new('s');
    if (v != NULL)
        v->u.s = g_strdup(string);
    return v;
}

GVariant *g_variant_new_int32(gint32 value)
{
    GVariant *v = variant_new('i');
    if (v != NULL)
        v->u.i32 = value;
    return v;
}

GVariant *g_variant_new_uint32(guint32 value)
{
    GVariant *v = variant_new('u');
    if (v != NULL)
        v->u.u32 = value;
    return v;
}

GVariant *g_variant_new_boolean(gboolean value)
{
    GVariant *v = variant_new('b');
    if (v != NULL)
        v->u.b = value;
    return v;
}

GVariant *g_variant_ref(GVariant *value)
{
    if (value != NULL)
        value->ref_count++;
    return value;
}

void g_variant_unref(GVariant *value)
{
    if (value == NULL)
        return;
    if (value->ref_count > 1U) {
        value->ref_count--;
        return;
    }
    if (value->type == 's')
        free(value->u.s);
    free(value);
}

const gchar *g_variant_get_type_string(GVariant *value)
{
    if (value == NULL)
        return "";
    switch (value->type) {
    case 's': return "s";
    case 'i': return "i";
    case 'u': return "u";
    case 'b': return "b";
    default:  return "?";
    }
}

const gchar *g_variant_get_string(GVariant *value, gsize *length)
{
    const gchar *s = (value != NULL && value->type == 's' && value->u.s != NULL) ? value->u.s : "";
    if (length != NULL)
        *length = strlen(s);
    return s;
}

gchar *g_variant_dup_string(GVariant *value, gsize *length)
{
    return g_strdup(g_variant_get_string(value, length));
}

gint32 g_variant_get_int32(GVariant *value)
{
    return (value != NULL && value->type == 'i') ? value->u.i32 : 0;
}

guint32 g_variant_get_uint32(GVariant *value)
{
    return (value != NULL && value->type == 'u') ? value->u.u32 : 0U;
}

gboolean g_variant_get_boolean(GVariant *value)
{
    return (value != NULL && value->type == 'b') ? value->u.b : FALSE;
}

/* ---- string utilities ---- */

gsize g_strlcpy(gchar *dest, const gchar *src, gsize dest_size)
{
    gsize len = (src != NULL) ? strlen(src) : 0U;
    if (dest_size > 0) {
        gsize n = len < dest_size - 1U ? len : dest_size - 1U;
        if (n > 0)
            memcpy(dest, src, n);
        dest[n] = '\0';
    }
    return len;
}

gsize g_strlcat(gchar *dest, const gchar *src, gsize dest_size)
{
    gsize dlen = strlen(dest);
    gsize slen = (src != NULL) ? strlen(src) : 0U;
    if (dlen < dest_size) {
        gsize room = dest_size - dlen - 1U;
        gsize n = slen < room ? slen : room;
        if (n > 0)
            memcpy(dest + dlen, src, n);
        dest[dlen + n] = '\0';
    }
    return dlen + slen;
}

gchar *g_strdup_vprintf(const gchar *format, va_list args)
{
    va_list copy;
    gchar stack_buf[512];
    gchar *out;
    int n;

    va_copy(copy, args);
    n = vsnprintf(stack_buf, sizeof(stack_buf), format, copy);
    va_end(copy);
    if (n < 0)
        return g_strdup("");
    if ((gsize)n < sizeof(stack_buf))
        return g_strdup(stack_buf);
    out = (gchar *)malloc((gsize)n + 1U);
    if (out == NULL)
        return NULL;
    vsnprintf(out, (gsize)n + 1U, format, args);
    return out;
}

gchar *g_strdup_printf(const gchar *format, ...)
{
    va_list args;
    gchar *out;
    va_start(args, format);
    out = g_strdup_vprintf(format, args);
    va_end(args);
    return out;
}

gchar *g_strconcat(const gchar *string1, ...)
{
    va_list args;
    const gchar *s;
    GString *acc = g_string_new(string1);

    va_start(args, string1);
    while ((s = va_arg(args, const gchar *)) != NULL)
        g_string_append(acc, s);
    va_end(args);
    return g_string_free(acc, FALSE);
}

gchar *g_strjoin(const gchar *separator, ...)
{
    va_list args;
    const gchar *s;
    GString *acc = g_string_new("");
    int first = 1;

    va_start(args, separator);
    while ((s = va_arg(args, const gchar *)) != NULL) {
        if (!first && separator != NULL)
            g_string_append(acc, separator);
        g_string_append(acc, s);
        first = 0;
    }
    va_end(args);
    return g_string_free(acc, FALSE);
}

gchar *g_strjoinv(const gchar *separator, gchar **str_array)
{
    GString *acc = g_string_new("");
    guint i;
    if (str_array == NULL)
        return g_string_free(acc, FALSE);
    for (i = 0; str_array[i] != NULL; i++) {
        if (i > 0 && separator != NULL)
            g_string_append(acc, separator);
        g_string_append(acc, str_array[i]);
    }
    return g_string_free(acc, FALSE);
}

gchar **g_strsplit(const gchar *string, const gchar *delimiter, gint max_tokens)
{
    gchar **out;
    guint count = 1;
    guint idx = 0;
    const gchar *cur;
    gsize dlen;

    if (string == NULL || delimiter == NULL)
        return NULL;
    dlen = strlen(delimiter);
    if (dlen == 0)
        return NULL;
    for (cur = string; (cur = strstr(cur, delimiter)) != NULL; cur += dlen) {
        if (max_tokens > 0 && (gint)count >= max_tokens)
            break;
        count++;
    }
    out = (gchar **)calloc(count + 1U, sizeof(gchar *));
    if (out == NULL)
        return NULL;
    cur = string;
    while (idx < count) {
        const gchar *next = NULL;
        if (idx + 1U < count)
            next = strstr(cur, delimiter);
        if (next != NULL) {
            gsize len = (gsize)(next - cur);
            out[idx] = (gchar *)malloc(len + 1U);
            if (out[idx] != NULL) {
                memcpy(out[idx], cur, len);
                out[idx][len] = '\0';
            }
            cur = next + dlen;
        } else {
            out[idx] = g_strdup(cur);
        }
        idx++;
    }
    out[count] = NULL;
    return out;
}

void g_strfreev(gchar **str_array)
{
    gchar **p;
    if (str_array == NULL)
        return;
    for (p = str_array; *p != NULL; p++)
        free(*p);
    free(str_array);
}

guint g_strv_length(gchar **str_array)
{
    guint n = 0;
    if (str_array == NULL)
        return 0;
    while (str_array[n] != NULL)
        n++;
    return n;
}

gint g_strcmp0(const gchar *str1, const gchar *str2)
{
    if (str1 == str2)
        return 0;
    if (str1 == NULL)
        return -1;
    if (str2 == NULL)
        return 1;
    return strcmp(str1, str2);
}

gboolean g_str_has_prefix(const gchar *str, const gchar *prefix)
{
    if (str == NULL || prefix == NULL)
        return FALSE;
    return strncmp(str, prefix, strlen(prefix)) == 0;
}

gboolean g_str_has_suffix(const gchar *str, const gchar *suffix)
{
    gsize slen, tlen;
    if (str == NULL || suffix == NULL)
        return FALSE;
    slen = strlen(str);
    tlen = strlen(suffix);
    return slen >= tlen && strcmp(str + slen - tlen, suffix) == 0;
}

gchar *g_strstrip(gchar *string)
{
    gchar *start;
    if (string == NULL)
        return NULL;
    start = string;
    while (*start == ' ' || *start == '\t' || *start == '\n' || *start == '\r')
        start++;
    if (start != string)
        memmove(string, start, strlen(start) + 1U);
    return g_strchomp(string);
}

gchar *g_strchomp(gchar *string)
{
    gsize len;
    if (string == NULL)
        return NULL;
    len = strlen(string);
    while (len > 0 && (string[len - 1U] == ' ' || string[len - 1U] == '\t' ||
                       string[len - 1U] == '\n' || string[len - 1U] == '\r'))
        string[--len] = '\0';
    return string;
}

gint g_ascii_isdigit(gchar c) { return c >= '0' && c <= '9'; }
gint g_ascii_isalnum(gchar c) { return g_ascii_isdigit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
gint g_ascii_islower(gchar c) { return c >= 'a' && c <= 'z'; }
gint g_ascii_isspace(gchar c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
gint g_ascii_tolower(gchar c) { return (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c; }
gint g_ascii_toupper(gchar c) { return (c >= 'a' && c <= 'z') ? c - 'a' + 'A' : c; }

gint g_ascii_strcasecmp(const gchar *s1, const gchar *s2)
{
    while (*s1 && *s2) {
        gint d = g_ascii_tolower(*s1) - g_ascii_tolower(*s2);
        if (d != 0)
            return d;
        s1++;
        s2++;
    }
    return g_ascii_tolower(*s1) - g_ascii_tolower(*s2);
}

gint g_ascii_strncasecmp(const gchar *s1, const gchar *s2, gsize n)
{
    gsize i;
    for (i = 0; i < n; i++) {
        gint d = g_ascii_tolower(s1[i]) - g_ascii_tolower(s2[i]);
        if (d != 0 || s1[i] == '\0')
            return d;
    }
    return 0;
}

gint64 g_ascii_strtoll(const gchar *nptr, gchar **endptr, guint base)
{
    const gchar *p = nptr;
    gint64 value = 0;
    int neg = 0;
    int any = 0;

    if (nptr == NULL)
        return 0;
    if (base == 0 || base == 1)
        base = 10;
    while (g_ascii_isspace(*p))
        p++;
    if (*p == '-') {
        neg = 1;
        p++;
    } else if (*p == '+') {
        p++;
    }
    if (base == 16 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
        p += 2;
    for (;;) {
        gchar c = *p;
        guint d;
        if (c >= '0' && c <= '9')
            d = (guint)(c - '0');
        else if (c >= 'a' && c <= 'z')
            d = (guint)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'Z')
            d = (guint)(c - 'A' + 10);
        else
            break;
        if (d >= base)
            break;
        value = value * (gint64)base + (gint64)d;
        any = 1;
        p++;
    }
    if (endptr != NULL)
        *endptr = (gchar *)(any ? p : nptr);
    return neg ? -value : value;
}

gdouble g_ascii_strtod(const gchar *nptr, gchar **endptr)
{
    gdouble value = 0.0;
    gdouble scale = 1.0;
    const gchar *p = nptr;
    int neg = 0;
    int seen_dot = 0;

    while (g_ascii_isspace(*p))
        p++;
    if (*p == '-') { neg = 1; p++; } else if (*p == '+') { p++; }
    while (g_ascii_isdigit(*p) || (*p == '.' && !seen_dot)) {
        if (*p == '.') {
            seen_dot = 1;
        } else if (!seen_dot) {
            value = value * 10.0 + (gdouble)(*p - '0');
        } else {
            scale /= 10.0;
            value += (gdouble)(*p - '0') * scale;
        }
        p++;
    }
    if (endptr != NULL)
        *endptr = (gchar *)p;
    return neg ? -value : value;
}

gint g_vsnprintf(gchar *string, gulong n, const gchar *format, va_list args)
{
    return vsnprintf(string, (gsize)n, format, args);
}

gint g_snprintf(gchar *string, gulong n, const gchar *format, ...)
{
    va_list args;
    int out;
    va_start(args, format);
    out = vsnprintf(string, (gsize)n, format, args);
    va_end(args);
    return out;
}

/* ---- paths / environment / time ---- */

gchar *g_build_filename(const gchar *first_element, ...)
{
    va_list args;
    const gchar *part;
    GString *acc = g_string_new(first_element);

    va_start(args, first_element);
    while ((part = va_arg(args, const gchar *)) != NULL) {
        gsize len = acc->len;
        if (len > 0 && acc->str[len - 1U] != '/')
            g_string_append(acc, "/");
        while (*part == '/')
            part++;
        g_string_append(acc, part);
    }
    va_end(args);
    return g_string_free(acc, FALSE);
}

gchar *g_path_get_basename(const gchar *file_name)
{
    const gchar *slash;
    if (file_name == NULL)
        return NULL;
    slash = strrchr(file_name, '/');
    return g_strdup(slash != NULL ? slash + 1 : file_name);
}

gchar *g_path_get_dirname(const gchar *file_name)
{
    const gchar *slash;
    if (file_name == NULL)
        return NULL;
    slash = strrchr(file_name, '/');
    if (slash == NULL)
        return g_strdup(".");
    if (slash == file_name)
        return g_strdup("/");
    return g_strndup(file_name, (gsize)(slash - file_name));
}

gboolean g_path_is_absolute(const gchar *file_name)
{
    return file_name != NULL && file_name[0] == '/';
}

const gchar *g_getenv(const gchar *variable)
{
    return getenv(variable);
}

const gchar *g_get_home_dir(void)
{
    const gchar *home = getenv("HOME");
    return home != NULL ? home : "/";
}

static const gchar *home_subdir(const gchar *sub)
{
    static gchar cache_buf[256];
    static gchar config_buf[256];
    static gchar data_buf[256];
    static gchar runtime_buf[256];
    gchar *buf = cache_buf;

    if (strcmp(sub, ".config") == 0)
        buf = config_buf;
    else if (strcmp(sub, ".local/share") == 0)
        buf = data_buf;
    else if (strcmp(sub, "tmp") == 0)
        buf = runtime_buf;
    snprintf(buf, 256, "%s/%s", g_get_home_dir(), sub);
    return buf;
}

const gchar *g_get_user_cache_dir(void)   { return home_subdir(".cache"); }
const gchar *g_get_user_config_dir(void)  { return home_subdir(".config"); }
const gchar *g_get_user_data_dir(void)    { return home_subdir(".local/share"); }
const gchar *g_get_user_runtime_dir(void) { return home_subdir("tmp"); }

const gchar *const *g_get_system_data_dirs(void)
{
    static const gchar *dirs[] = { "/usr/share", "/usr/local/share", NULL };
    return (const gchar *const *)dirs;
}

const gchar *const *g_get_language_names(void)
{
    static const gchar *names[] = { "C", "POSIX", NULL };
    return (const gchar *const *)names;
}

static const gchar *application_name = "True Unix";

const gchar *g_get_application_name(void)
{
    return application_name;
}

void g_set_application_name(const gchar *name)
{
    if (name != NULL)
        application_name = name;
}

const gchar *g_get_prgname(void)
{
    return "trueunix";
}

void g_get_current_time(void *timeval)
{
    if (timeval != NULL) {
        GTimeVal *tv = (GTimeVal *)timeval;
        tv->tv_sec = (glong)time(NULL);
        tv->tv_usec = 0;
    }
}

gboolean g_source_remove(guint tag)
{
    GMainContext *ctx = g_main_context_default();
    int i;
    for (i = 0; i < MAX_GLIB_SOURCES; i++) {
        if (ctx->sources[i].used && ctx->sources[i].id == tag) {
            ctx->sources[i].used = 0;
            return TRUE;
        }
    }
    return FALSE;
}

guint g_timeout_add_full(gint priority, guint interval, GSourceFunc function,
                         gpointer data, GDestroyNotify notify)
{
    (void)priority;
    (void)notify;
    return g_timeout_add(interval, function, data);
}

guint g_timeout_add_seconds(guint interval, GSourceFunc function, gpointer data)
{
    return g_timeout_add(interval * 1000U, function, data);
}

gint64 g_get_real_time(void)
{
    return (gint64)time(NULL) * 1000000;
}

/* ---- memory / misc ---- */

gpointer g_memdup(gconstpointer mem, guint byte_size)
{
    return g_memdup2(mem, (gsize)byte_size);
}

gpointer g_memdup2(gconstpointer mem, gsize byte_size)
{
    gpointer out;
    if (mem == NULL || byte_size == 0)
        return NULL;
    out = malloc(byte_size);
    if (out != NULL)
        memcpy(out, mem, byte_size);
    return out;
}

gpointer g_realloc_n(gpointer mem, gsize n_blocks, gsize n_block_bytes)
{
    return realloc(mem, n_blocks * n_block_bytes);
}

gpointer g_slice_alloc(gsize block_size) { return malloc(block_size); }
gpointer g_slice_alloc0(gsize block_size) { return calloc(1, block_size); }
void g_slice_free1(gsize block_size, gpointer mem_ptr)
{
    (void)block_size;
    free(mem_ptr);
}

guint g_random_int_range(guint begin, guint end)
{
    static guint state = 0x12345678U;
    if (end <= begin)
        return begin;
    state = state * 1103515245U + 12345U;
    return begin + (state >> 8) % (end - begin);
}

const gchar *g_intern_static_string(const gchar *string)
{
    return string;
}

guint32 g_quark_from_static_string(const gchar *string)
{
    static const gchar *quarks[64];
    static guint32 next_quark = 1U;
    guint32 i;
    if (string == NULL)
        return 0;
    for (i = 0; i < next_quark - 1U && i < 64U; i++) {
        if (quarks[i] == string || (quarks[i] != NULL && strcmp(quarks[i], string) == 0))
            return i + 1U;
    }
    if (next_quark <= 64U)
        quarks[next_quark - 1U] = string;
    return next_quark++;
}

gpointer g_once(GOnce *once, GThreadFunc func, gpointer arg)
{
    if (once->status == 0) {
        once->status = 1;
        once->retval = func(arg);
        once->status = 2;
    }
    return once->retval;
}

guint g_hash_table_foreach_remove(GHashTable *hash_table, GHRFunc func, gpointer user_data)
{
    guint removed = 0;
    guint i;
    if (hash_table == NULL || func == NULL)
        return 0;
    for (i = 0; i < G_HASH_BUCKETS; i++) {
        struct g_hash_node *node = hash_table->buckets[i];
        struct g_hash_node *prev = NULL;
        while (node != NULL) {
            struct g_hash_node *next = node->next;
            if (func(node->key, node->value, user_data)) {
                if (prev != NULL)
                    prev->next = next;
                else
                    hash_table->buckets[i] = next;
                if (hash_table->key_destroy_func != NULL)
                    hash_table->key_destroy_func(node->key);
                if (hash_table->value_destroy_func != NULL)
                    hash_table->value_destroy_func(node->value);
                free(node);
                hash_table->size--;
                removed++;
            } else {
                prev = node;
            }
            node = next;
        }
    }
    return removed;
}

void g_warning(const gchar *format, ...)
{
    va_list args;
    gchar buf[512];
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    fputs("** WARNING **: ", stderr);
    fputs(buf, stderr);
    fputs("\n", stderr);
}

void g_debug(const gchar *format, ...)
{
    va_list args;
    gchar buf[512];
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    fputs(buf, stderr);
    fputs("\n", stderr);
}

void g_print(const gchar *format, ...)
{
    va_list args;
    gchar buf[512];
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    fputs(buf, stdout);
}

/* ---- errors ---- */

void g_set_error(GError **err, guint32 domain, gint code, const gchar *format, ...)
{
    va_list args;
    gchar *message;
    if (err == NULL)
        return;
    va_start(args, format);
    message = g_strdup_vprintf(format, args);
    va_end(args);
    if (*err != NULL)
        g_error_free(*err);
    *err = g_error_new_literal(domain, code, message);
    free(message);
}

void g_set_error_literal(GError **err, guint32 domain, gint code, const gchar *message)
{
    if (err == NULL)
        return;
    if (*err != NULL)
        g_error_free(*err);
    *err = g_error_new_literal(domain, code, message);
}

gboolean g_error_matches(const GError *error, guint32 domain, gint code)
{
    return error != NULL && error->domain == domain && error->code == code;
}

void g_propagate_error(GError **dest, GError *src)
{
    if (dest == NULL) {
        g_error_free(src);
        return;
    }
    if (*dest != NULL)
        g_error_free(*dest);
    *dest = src;
}

/* ---- utf8 / charset ---- */

gboolean g_utf8_validate(const gchar *str, gssize max_len, const gchar **end)
{
    const guchar *p = (const guchar *)str;
    gssize remaining = max_len;

    while ((remaining < 0 || remaining > 0) && *p != '\0') {
        guchar c = *p;
        guint len;
        guint i;

        if (c < 0x80)
            len = 1;
        else if ((c & 0xE0) == 0xC0)
            len = 2;
        else if ((c & 0xF0) == 0xE0)
            len = 3;
        else if ((c & 0xF8) == 0xF0)
            len = 4;
        else
            goto invalid;
        if (remaining > 0 && (gssize)len > remaining)
            goto invalid;
        for (i = 1; i < len; i++) {
            if ((p[i] & 0xC0) != 0x80)
                goto invalid;
        }
        p += len;
        if (remaining > 0)
            remaining -= (gssize)len;
    }
    if (end != NULL)
        *end = (const gchar *)p;
    return TRUE;

invalid:
    if (end != NULL)
        *end = (const gchar *)p;
    return FALSE;
}

gunichar g_utf8_get_char(const gchar *p)
{
    if (p == NULL)
        return 0;
    if (((unsigned char)p[0] & 0x80) == 0)
        return (gunichar)(unsigned char)p[0];
    if (((unsigned char)p[0] & 0xE0) == 0xC0)
        return (gunichar)(((unsigned char)p[0] & 0x1F) << 6) |
               ((unsigned char)p[1] & 0x3F);
    if (((unsigned char)p[0] & 0xF0) == 0xE0)
        return (gunichar)(((unsigned char)p[0] & 0x0F) << 12) |
               (gunichar)(((unsigned char)p[1] & 0x3F) << 6) |
               ((unsigned char)p[2] & 0x3F);
    return (gunichar)(((unsigned char)p[0] & 0x07) << 18) |
           (gunichar)(((unsigned char)p[1] & 0x3F) << 12) |
           (gunichar)(((unsigned char)p[2] & 0x3F) << 6) |
           ((unsigned char)p[3] & 0x3F);
}

gchar *g_utf8_offset_to_pointer(const gchar *str, glong offset)
{
    gchar *p = (gchar *)str;
    while (*p != '\0' && offset > 0) {
        p++;
        while (((unsigned char)*p & 0xC0) == 0x80)
            p++;
        offset--;
    }
    return p;
}

gint g_unichar_to_utf8(gunichar c, gchar *outbuf)
{
    if (c < 0x80U) {
        if (outbuf != NULL) outbuf[0] = (gchar)c;
        return 1;
    }
    if (c < 0x800U) {
        if (outbuf != NULL) {
            outbuf[0] = (gchar)(0xC0U | (c >> 6));
            outbuf[1] = (gchar)(0x80U | (c & 0x3FU));
        }
        return 2;
    }
    if (c < 0x10000U) {
        if (outbuf != NULL) {
            outbuf[0] = (gchar)(0xE0U | (c >> 12));
            outbuf[1] = (gchar)(0x80U | ((c >> 6) & 0x3FU));
            outbuf[2] = (gchar)(0x80U | (c & 0x3FU));
        }
        return 3;
    }
    if (outbuf != NULL) {
        outbuf[0] = (gchar)(0xF0U | (c >> 18));
        outbuf[1] = (gchar)(0x80U | ((c >> 12) & 0x3FU));
        outbuf[2] = (gchar)(0x80U | ((c >> 6) & 0x3FU));
        outbuf[3] = (gchar)(0x80U | (c & 0x3FU));
    }
    return 4;
}

gunichar g_unichar_totitle(gunichar c)
{
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 'A';
    return c;
}

gchar *g_convert(const gchar *str, gssize len, const gchar *to_codeset,
                 const gchar *from_codeset, gsize *bytes_read,
                 gsize *bytes_written, GError **error)
{
    gchar *out;
    gsize n = (len < 0) ? strlen(str) : (gsize)len;
    (void)to_codeset;
    (void)from_codeset;
    (void)error;
    out = (gchar *)malloc(n + 1U);
    if (out == NULL)
        return NULL;
    memcpy(out, str, n);
    out[n] = '\0';
    if (bytes_read != NULL) *bytes_read = n;
    if (bytes_written != NULL) *bytes_written = n;
    return out;
}

void *g_iconv_open(const gchar *to_codeset, const gchar *from_codeset)
{
    (void)to_codeset; (void)from_codeset;
    return (void *)1;
}

gsize g_iconv(void *converter, gchar **inbuf, gsize *inbytes_left,
              gchar **outbuf, gsize *outbytes_left)
{
    gsize n;
    (void)converter;
    if (inbuf == NULL || outbuf == NULL)
        return 0;
    n = (*inbytes_left < *outbytes_left) ? *inbytes_left : *outbytes_left;
    memcpy(*outbuf, *inbuf, n);
    *inbuf += n; *inbytes_left -= n;
    *outbuf += n; *outbytes_left -= n;
    return 0;
}

gint g_iconv_close(void *converter)
{
    (void)converter;
    return 0;
}

gchar *g_filename_from_utf8(const gchar *utf8string, gssize len, gsize *bytes_read,
                           gsize *bytes_written, GError **error)
{
    gchar *out = g_strdup(utf8string);
    gsize n = (len < 0) ? strlen(utf8string) : (gsize)len;
    (void)error;
    if (bytes_read != NULL) *bytes_read = n;
    if (bytes_written != NULL) *bytes_written = n;
    return out;
}

gchar *g_filename_to_uri(const gchar *filename, const gchar *hostname, GError **error)
{
    (void)hostname;
    (void)error;
    return g_strconcat("file://", filename, NULL);
}

gchar *g_filename_from_uri(const gchar *uri, gchar **hostname, GError **error)
{
    (void)error;
    if (hostname != NULL)
        *hostname = NULL;
    if (uri == NULL)
        return NULL;
    if (g_str_has_prefix(uri, "file://"))
        return g_strdup(uri + 7);
    return g_strdup(uri);
}

gchar **g_uri_list_extract_uris(const gchar *uri_list)
{
    gchar **lines = g_strsplit(uri_list, "\n", 0);
    guint total = g_strv_length(lines);
    gchar **out = (gchar **)calloc(total + 1U, sizeof(gchar *));
    guint i;
    guint j = 0;
    if (out == NULL) {
        g_strfreev(lines);
        return NULL;
    }
    for (i = 0; i < total; i++) {
        gchar *line = g_strstrip(lines[i]);
        if (*line == '\0' || *line == '#')
            continue;
        out[j++] = g_strdup(line);
    }
    g_strfreev(lines);
    return out;
}

/* ---- mutex (single-threaded True Unix subset) ---- */

void g_mutex_init(GMutex *mutex) { if (mutex) mutex->locked = 0; }
void g_mutex_clear(GMutex *mutex) { if (mutex) mutex->locked = 0; }
void g_mutex_lock(GMutex *mutex) { if (mutex) mutex->locked++; }
void g_mutex_unlock(GMutex *mutex) { if (mutex && mutex->locked > 0) mutex->locked--; }

/* ---- shell / spawn / file helpers ---- */

extern char **environ;

gboolean g_shell_parse_argv(const gchar *command_line, gint *argcp, gchar ***argvp, GError **error)
{
    GPtrArray *args;
    const gchar *p = command_line;
    GString *cur;

    (void)error;
    if (command_line == NULL || argvp == NULL)
        return FALSE;
    args = g_ptr_array_new_with_free_func(free);
    cur = g_string_new("");
    while (*p != '\0') {
        if (g_ascii_isspace(*p)) {
            if (cur->len > 0) {
                g_ptr_array_add(args, g_strdup(cur->str));
                g_string_assign(cur, "");
            }
            p++;
            continue;
        }
        if (*p == '\'' || *p == '"') {
            gchar quote = *p++;
            while (*p != '\0' && *p != quote)
                g_string_append_c(cur, *p++);
            if (*p == quote)
                p++;
            continue;
        }
        if (*p == '\\' && p[1] != '\0') {
            p++;
            g_string_append_c(cur, *p++);
            continue;
        }
        g_string_append_c(cur, *p++);
    }
    if (cur->len > 0)
        g_ptr_array_add(args, g_strdup(cur->str));
    g_string_free(cur, TRUE);
    g_ptr_array_add(args, NULL);
    if (argcp != NULL)
        *argcp = (gint)(args->len - 1U);
    *argvp = (gchar **)g_ptr_array_free(args, FALSE);
    return TRUE;
}

gboolean g_spawn_async(const gchar *working_directory, gchar **argv, gchar **envp,
                       gint flags, void *child_setup, gpointer user_data,
                       gint *child_pid, GError **error)
{
    pid_t pid;
    (void)flags;
    (void)child_setup;
    (void)user_data;
    (void)error;
    if (argv == NULL || argv[0] == NULL)
        return FALSE;
    pid = fork();
    if (pid < 0)
        return FALSE;
    if (pid == 0) {
        if (working_directory != NULL && chdir(working_directory) < 0)
            _exit(127);
        execve(argv[0], argv, envp != NULL ? envp : environ);
        _exit(127);
    }
    if (child_pid != NULL)
        *child_pid = (gint)pid;
    return TRUE;
}

gboolean g_spawn_command_line_async(const gchar *command_line, GError **error)
{
    gchar **argv = NULL;
    gboolean ok;
    if (!g_shell_parse_argv(command_line, NULL, &argv, error))
        return FALSE;
    ok = g_spawn_async(NULL, argv, NULL, 0, NULL, NULL, NULL, error);
    g_strfreev(argv);
    return ok;
}

gboolean g_spawn_sync(const gchar *working_directory, gchar **argv, gchar **envp,
                      gint flags, void *child_setup, gpointer user_data,
                      gchar **standard_output, gchar **standard_error,
                      gint *wait_status, GError **error)
{
    int out_pipe[2];
    pid_t pid;
    GString *out;
    gchar buf[128];
    int n;
    int status = 0;

    (void)flags;
    (void)child_setup;
    (void)user_data;
    (void)error;
    if (argv == NULL || argv[0] == NULL)
        return FALSE;
    if (standard_output != NULL && pipe(out_pipe) < 0)
        return FALSE;
    pid = fork();
    if (pid < 0)
        return FALSE;
    if (pid == 0) {
        if (standard_output != NULL) {
            close(out_pipe[0]);
            dup2(out_pipe[1], 1);
            close(out_pipe[1]);
        }
        if (working_directory != NULL && chdir(working_directory) < 0)
            _exit(127);
        execve(argv[0], argv, envp != NULL ? envp : environ);
        _exit(127);
    }
    out = g_string_new("");
    if (standard_output != NULL) {
        close(out_pipe[1]);
        while ((n = (int)read(out_pipe[0], buf, sizeof(buf))) > 0)
            g_string_append_len(out, buf, (gsize)n);
        close(out_pipe[0]);
    }
    waitpid(pid, &status, 0);
    if (wait_status != NULL)
        *wait_status = status;
    if (standard_output != NULL)
        *standard_output = g_string_free(out, FALSE);
    else
        g_string_free(out, TRUE);
    if (standard_error != NULL)
        *standard_error = NULL;
    return TRUE;
}

gboolean g_file_get_contents(const gchar *filename, gchar **contents,
                             gsize *length, GError **error)
{
    int fd;
    gsize cap = 4096U;
    gsize len = 0;
    gchar *buf = (gchar *)malloc(cap + 1U);

    if (buf == NULL)
        return FALSE;
    fd = open(filename, O_RDONLY);
    if (fd < 0) {
        free(buf);
        if (error != NULL)
            g_set_error(error, 1U, 2, "Failed to open file \"%s\": cannot open", filename);
        return FALSE;
    }
    for (;;) {
        int n;
        if (len == cap) {
            gchar *grown;
            cap *= 2U;
            grown = (gchar *)realloc(buf, cap + 1U);
            if (grown == NULL) {
                free(buf);
                close(fd);
                return FALSE;
            }
            buf = grown;
        }
        n = (int)read(fd, buf + len, cap - len);
        if (n < 0) {
            free(buf);
            close(fd);
            return FALSE;
        }
        if (n == 0)
            break;
        len += (gsize)n;
    }
    close(fd);
    buf[len] = '\0';
    if (contents != NULL)
        *contents = buf;
    else
        free(buf);
    if (length != NULL)
        *length = len;
    return TRUE;
}

gboolean g_file_set_contents(const gchar *filename, const gchar *contents,
                             gssize length, GError **error)
{
    int fd;
    gsize len = length < 0 ? strlen(contents) : (gsize)length;
    gsize done = 0;
    (void)error;
    fd = creat(filename, 0644);
    if (fd < 0)
        return FALSE;
    while (done < len) {
        int n = (int)write(fd, contents + done, len - done);
        if (n <= 0) {
            close(fd);
            return FALSE;
        }
        done += (gsize)n;
    }
    close(fd);
    return TRUE;
}

gboolean g_file_test(const gchar *filename, gint test)
{
    struct stat st;
    if (filename == NULL)
        return FALSE;
    if (stat(filename, &st) < 0)
        return FALSE;
    if ((test & 8) != 0) /* G_FILE_TEST_EXISTS */
        return TRUE;
    if ((test & 1) != 0 && S_ISREG(st.st_mode))
        return TRUE;
    if ((test & 2) != 0 && S_ISDIR(st.st_mode))
        return TRUE;
    if ((test & 4) != 0 && (st.st_mode & 0111) != 0)
        return TRUE;
    return FALSE;
}

gchar *g_find_program_in_path(const gchar *program)
{
    const gchar *path = getenv("PATH");
    gchar **dirs;
    guint i;
    gchar *found = NULL;
    if (program == NULL)
        return NULL;
    if (strchr(program, '/') != NULL)
        return g_file_test(program, 4) ? g_strdup(program) : NULL;
    if (path == NULL)
        path = "/usr/bin:/bin";
    dirs = g_strsplit(path, ":", 0);
    for (i = 0; dirs[i] != NULL; i++) {
        gchar *cand = g_build_filename(dirs[i], program, NULL);
        if (g_file_test(cand, 4) && !g_file_test(cand, 2))
            found = cand;
        else
            free(cand);
        if (found != NULL)
            break;
    }
    g_strfreev(dirs);
    return found;
}

gint g_mkstemp(gchar *tmpl)
{
    static guint counter = 0;
    gsize len = strlen(tmpl);
    int fd = -1;
    guint attempt;
    if (len < 6)
        return -1;
    for (attempt = 0; attempt < 100U; attempt++) {
        guint value = (guint)getpid() * 1000U + counter++ + attempt;
        int i;
        for (i = 0; i < 6; i++) {
            static const char charset[] = "abcdefghijklmnopqrstuvwxyz0123456789";
            tmpl[len - 6U + (gsize)i] = charset[value % 36U];
            value /= 36U;
        }
        fd = open(tmpl, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0)
            break;
    }
    return fd;
}

gint g_mkdir_with_parents(const gchar *pathname, gint mode)
{
    gchar *path;
    gsize i;
    gsize len;
    if (pathname == NULL)
        return -1;
    path = g_strdup(pathname);
    len = strlen(path);
    for (i = 1; i <= len; i++) {
        if (path[i] == '/' || path[i] == '\0') {
            gchar saved = path[i];
            path[i] = '\0';
            if (mkdir(path, (int)mode) < 0 && g_file_test(path, 2) == FALSE) {
                path[i] = saved;
                free(path);
                return -1;
            }
            path[i] = saved;
        }
    }
    free(path);
    return g_file_test(pathname, 2) ? 0 : -1;
}

/* ---- GString extras ---- */

GString *g_string_sized_new(gsize dfl_size)
{
    GString *s = (GString *)calloc(1, sizeof(GString));
    if (s == NULL)
        return NULL;
    s->allocated_len = dfl_size + 1U;
    s->str = (gchar *)calloc(1, s->allocated_len);
    if (s->str == NULL) {
        free(s);
        return NULL;
    }
    return s;
}

GString *g_string_append_c(GString *string, gchar c)
{
    gchar tmp[2];
    tmp[0] = c;
    tmp[1] = '\0';
    return g_string_append(string, tmp);
}

GString *g_string_append_len(GString *string, const gchar *val, gssize len)
{
    gssize i;
    if (string == NULL || val == NULL)
        return string;
    for (i = 0; i < len && val[i] != '\0'; i++)
        g_string_append_c(string, val[i]);
    return string;
}

GString *g_string_append_printf(GString *string, const gchar *format, ...)
{
    va_list args;
    gchar *tmp;
    va_start(args, format);
    tmp = g_strdup_vprintf(format, args);
    va_end(args);
    if (tmp != NULL) {
        g_string_append(string, tmp);
        free(tmp);
    }
    return string;
}

GString *g_string_assign(GString *string, const gchar *rval)
{
    if (string == NULL)
        return NULL;
    string->len = 0;
    if (string->str != NULL)
        string->str[0] = '\0';
    return rval != NULL ? g_string_append(string, rval) : string;
}

/* ---- gstdio wrappers ---- */

int g_access(const gchar *filename, int mode)
{
    struct stat st;
    if (stat(filename, &st) < 0)
        return -1;
    if (mode == 0)
        return 0;
    if ((mode & 4) != 0 && (st.st_mode & 0444) == 0) return -1;
    if ((mode & 2) != 0 && (st.st_mode & 0222) == 0) return -1;
    if ((mode & 1) != 0 && (st.st_mode & 0111) == 0) return -1;
    return 0;
}

int g_chmod(const gchar *filename, int mode) { return chmod(filename, (mode_t)mode); }
int g_open(const gchar *filename, int flags, int mode) { return open(filename, flags, mode); }
int g_rename(const gchar *oldname, const gchar *newname) { return rename(oldname, newname); }
int g_mkdir(const gchar *dirname, int mode) { return mkdir(dirname, (mode_t)mode); }
int g_stat(const gchar *filename, struct stat *buf) { return stat(filename, buf); }
int g_unlink(const gchar *filename) { return unlink(filename); }
int g_remove(const gchar *filename) { return unlink(filename); }
int g_rmdir(const gchar *dirname) { (void)dirname; return -1; }
FILE *g_fopen(const gchar *filename, const gchar *mode) { (void)filename; (void)mode; return NULL; }

/* ---- GKeyFile ---- */

#include <dirent.h>

struct g_key_entry {
    gchar *key;
    gchar *value;
};

struct g_key_group {
    gchar *name;
    struct g_key_entry *entries;
    guint n_entries;
};

struct _GKeyFile {
    struct g_key_group *groups;
    guint n_groups;
};

GKeyFile *g_key_file_new(void)
{
    return (GKeyFile *)calloc(1, sizeof(GKeyFile));
}

static struct g_key_group *key_file_find_group(GKeyFile *kf, const gchar *name)
{
    guint i;
    if (kf == NULL || name == NULL)
        return NULL;
    for (i = 0; i < kf->n_groups; i++) {
        if (strcmp(kf->groups[i].name, name) == 0)
            return &kf->groups[i];
    }
    return NULL;
}

static struct g_key_group *key_file_add_group(GKeyFile *kf, const gchar *name)
{
    struct g_key_group *grown = (struct g_key_group *)realloc(
        kf->groups, (kf->n_groups + 1U) * sizeof(struct g_key_group));
    if (grown == NULL)
        return NULL;
    kf->groups = grown;
    memset(&kf->groups[kf->n_groups], 0, sizeof(struct g_key_group));
    kf->groups[kf->n_groups].name = g_strdup(name);
    return &kf->groups[kf->n_groups++];
}

static struct g_key_entry *key_group_find(struct g_key_group *group, const gchar *key)
{
    guint i;
    if (group == NULL)
        return NULL;
    for (i = 0; i < group->n_entries; i++) {
        if (strcmp(group->entries[i].key, key) == 0)
            return &group->entries[i];
    }
    return NULL;
}

static void key_group_set(struct g_key_group *group, const gchar *key, const gchar *value)
{
    struct g_key_entry *entry = key_group_find(group, key);
    if (entry != NULL) {
        free(entry->value);
        entry->value = g_strdup(value);
        return;
    }
    {
        struct g_key_entry *grown = (struct g_key_entry *)realloc(
            group->entries, (group->n_entries + 1U) * sizeof(struct g_key_entry));
        if (grown == NULL)
            return;
        group->entries = grown;
        group->entries[group->n_entries].key = g_strdup(key);
        group->entries[group->n_entries].value = g_strdup(value);
        group->n_entries++;
    }
}

void g_key_file_free(GKeyFile *key_file)
{
    guint i, j;
    if (key_file == NULL)
        return;
    for (i = 0; i < key_file->n_groups; i++) {
        for (j = 0; j < key_file->groups[i].n_entries; j++) {
            free(key_file->groups[i].entries[j].key);
            free(key_file->groups[i].entries[j].value);
        }
        free(key_file->groups[i].entries);
        free(key_file->groups[i].name);
    }
    free(key_file->groups);
    free(key_file);
}

gboolean g_key_file_load_from_file(GKeyFile *key_file, const gchar *file, gint flags, GError **error)
{
    gchar *contents = NULL;
    gchar *line;
    struct g_key_group *current = NULL;

    (void)flags;
    if (!g_file_get_contents(file, &contents, NULL, error))
        return FALSE;
    line = contents;
    while (*line != '\0') {
        gchar *end = strchr(line, '\n');
        gchar *stripped;
        if (end != NULL)
            *end = '\0';
        stripped = g_strstrip(line);
        if (*stripped != '\0' && *stripped != '#') {
            if (*stripped == '[') {
                gchar *close = strchr(stripped, ']');
                if (close != NULL) {
                    *close = '\0';
                    current = key_file_add_group(key_file, stripped + 1);
                }
            } else if (current != NULL) {
                gchar *eq = strchr(stripped, '=');
                if (eq != NULL) {
                    *eq = '\0';
                    key_group_set(current, g_strstrip(stripped), g_strstrip(eq + 1));
                }
            }
        }
        if (end == NULL)
            break;
        line = end + 1;
    }
    free(contents);
    return TRUE;
}

gboolean g_key_file_has_group(GKeyFile *key_file, const gchar *group_name)
{
    return key_file_find_group(key_file, group_name) != NULL;
}

gboolean g_key_file_has_key(GKeyFile *key_file, const gchar *group_name,
                            const gchar *key, GError **error)
{
    struct g_key_group *group = key_file_find_group(key_file, group_name);
    gboolean found = key_group_find(group, key) != NULL;
    if (!found && error != NULL)
        g_set_error_literal(error, 1U, 5, "Key file does not have key");
    return found;
}

gchar *g_key_file_get_string(GKeyFile *key_file, const gchar *group_name,
                             const gchar *key, GError **error)
{
    struct g_key_group *group = key_file_find_group(key_file, group_name);
    struct g_key_entry *entry = key_group_find(group, key);
    if (entry == NULL) {
        if (error != NULL)
            g_set_error_literal(error, 1U, 5, "Key file does not have key");
        return NULL;
    }
    return g_strdup(entry->value);
}

gchar *g_key_file_get_value(GKeyFile *key_file, const gchar *group_name,
                            const gchar *key, GError **error)
{
    return g_key_file_get_string(key_file, group_name, key, error);
}

gchar **g_key_file_get_string_list(GKeyFile *key_file, const gchar *group_name,
                                   const gchar *key, gsize *length, GError **error)
{
    gchar *value = g_key_file_get_string(key_file, group_name, key, error);
    gchar **list;
    guint n;
    if (value == NULL)
        return NULL;
    list = g_strsplit(value, ";", 0);
    free(value);
    n = g_strv_length(list);
    if (n > 0 && list[n - 1U][0] == '\0') {
        free(list[n - 1U]);
        list[n - 1U] = NULL;
        n--;
    }
    if (length != NULL)
        *length = n;
    return list;
}

gchar **g_key_file_get_groups(GKeyFile *key_file, gsize *length)
{
    gchar **out;
    guint i;
    if (key_file == NULL)
        return NULL;
    out = (gchar **)calloc(key_file->n_groups + 1U, sizeof(gchar *));
    if (out == NULL)
        return NULL;
    for (i = 0; i < key_file->n_groups; i++)
        out[i] = g_strdup(key_file->groups[i].name);
    if (length != NULL)
        *length = key_file->n_groups;
    return out;
}

gchar **g_key_file_get_keys(GKeyFile *key_file, const gchar *group_name,
                            gsize *length, GError **error)
{
    struct g_key_group *group = key_file_find_group(key_file, group_name);
    gchar **out;
    guint i;
    if (group == NULL) {
        if (error != NULL)
            g_set_error_literal(error, 1U, 5, "Group not found");
        return NULL;
    }
    out = (gchar **)calloc(group->n_entries + 1U, sizeof(gchar *));
    if (out == NULL)
        return NULL;
    for (i = 0; i < group->n_entries; i++)
        out[i] = g_strdup(group->entries[i].key);
    if (length != NULL)
        *length = group->n_entries;
    return out;
}

void g_key_file_set_string(GKeyFile *key_file, const gchar *group_name,
                           const gchar *key, const gchar *string)
{
    struct g_key_group *group = key_file_find_group(key_file, group_name);
    if (group == NULL)
        group = key_file_add_group(key_file, group_name);
    if (group != NULL)
        key_group_set(group, key, string);
}

void g_key_file_set_string_list(GKeyFile *key_file, const gchar *group_name,
                                const gchar *key, const gchar *const list[], gsize length)
{
    GString *joined = g_string_new("");
    gsize i;
    for (i = 0; i < length; i++) {
        g_string_append(joined, list[i]);
        g_string_append_c(joined, ';');
    }
    g_key_file_set_string(key_file, group_name, key, joined->str);
    g_string_free(joined, TRUE);
}

/* ---- GDir ---- */

struct _GDir {
    DIR *dir;
    gchar name[256];
};

GDir *g_dir_open(const gchar *path, guint flags, GError **error)
{
    DIR *d;
    GDir *dir;

    (void)flags;
    d = opendir(path);
    if (d == NULL) {
        if (error != NULL)
            g_set_error(error, 1U, 4, "Error opening directory '%s'", path);
        return NULL;
    }
    dir = (GDir *)calloc(1, sizeof(GDir));
    if (dir == NULL) {
        closedir(d);
        return NULL;
    }
    dir->dir = d;
    return dir;
}

const gchar *g_dir_read_name(GDir *dir)
{
    struct dirent *entry;
    if (dir == NULL)
        return NULL;
    entry = readdir(dir->dir);
    if (entry == NULL)
        return NULL;
    g_strlcpy(dir->name, entry->d_name, sizeof(dir->name));
    return dir->name;
}

void g_dir_close(GDir *dir)
{
    if (dir == NULL)
        return;
    closedir(dir->dir);
    free(dir);
}

/* ---- GChecksum ---- */

struct _GChecksum {
    guint32 state;
    guint8 digest[4];
    gchar hex[9];
    gint type;
    gboolean finished;
};

GChecksum *g_checksum_new(gint checksum_type)
{
    GChecksum *sum = (GChecksum *)calloc(1, sizeof(GChecksum));
    if (sum != NULL) {
        sum->state = 2166136261U;
        sum->type = checksum_type;
    }
    return sum;
}

void g_checksum_update(GChecksum *checksum, const guchar *data, gssize length)
{
    gssize i;
    if (checksum == NULL || data == NULL)
        return;
    for (i = 0; i < length; i++) {
        checksum->state ^= (guint32)data[i];
        checksum->state *= 16777619U;
    }
    checksum->finished = FALSE;
}

const gchar *g_checksum_get_string(GChecksum *checksum)
{
    static const char hexdigits[] = "0123456789abcdef";
    guint32 v;
    int i;

    if (checksum == NULL)
        return NULL;
    if (!checksum->finished) {
        v = checksum->state;
        for (i = 3; i >= 0; i--) {
            checksum->digest[i] = (guint8)(v & 0xFFU);
            v >>= 8;
        }
        for (i = 0; i < 4; i++) {
            checksum->hex[i * 2] = hexdigits[(checksum->digest[i] >> 4) & 0xFU];
            checksum->hex[i * 2 + 1] = hexdigits[checksum->digest[i] & 0xFU];
        }
        checksum->hex[8] = '\0';
        checksum->finished = TRUE;
    }
    return checksum->hex;
}

void g_checksum_get_digest(GChecksum *checksum, guint8 *buffer, gsize *digest_len)
{
    if (checksum == NULL || buffer == NULL)
        return;
    g_checksum_get_string(checksum);
    memcpy(buffer, checksum->digest, 4);
    if (digest_len != NULL)
        *digest_len = 4;
}

void g_checksum_free(GChecksum *checksum)
{
    free(checksum);
}

gchar *g_compute_checksum_for_data(gint checksum_type, const guchar *data, gsize length)
{
    GChecksum *sum = g_checksum_new(checksum_type);
    gchar *out;
    g_checksum_update(sum, data, (gssize)length);
    out = g_strdup(g_checksum_get_string(sum));
    g_checksum_free(sum);
    return out;
}

/* ---- regex (bring-up stub: never matches) ---- */

struct _GRegex {
    gchar *pattern;
};

GRegex *g_regex_new(const gchar *pattern, guint compile_options, guint match_options, GError **error)
{
    GRegex *regex = (GRegex *)calloc(1, sizeof(GRegex));
    (void)compile_options;
    (void)match_options;
    (void)error;
    if (regex != NULL)
        regex->pattern = g_strdup(pattern);
    return regex;
}

void g_regex_unref(GRegex *regex)
{
    if (regex == NULL)
        return;
    free(regex->pattern);
    free(regex);
}

gboolean g_regex_match(GRegex *regex, const gchar *string, guint match_options, GMatchInfo **match_info)
{
    (void)regex;
    (void)string;
    (void)match_options;
    if (match_info != NULL)
        *match_info = NULL;
    return FALSE;
}

gboolean g_match_info_matches(const GMatchInfo *match_info)
{
    (void)match_info;
    return FALSE;
}

gboolean g_match_info_is_partial_match(const GMatchInfo *match_info)
{
    (void)match_info;
    return FALSE;
}

gchar *g_match_info_fetch_named(const GMatchInfo *match_info, const gchar *name)
{
    (void)match_info;
    (void)name;
    return NULL;
}

void g_match_info_free(GMatchInfo *match_info)
{
    (void)match_info;
}

/* ---- GMarkup ---- */

struct _GMarkupParseContext {
    const GMarkupParser *parser;
    gpointer user_data;
    GDestroyNotify user_data_dnotify;
};

GMarkupParseContext *g_markup_parse_context_new(const GMarkupParser *parser, guint flags,
                                                gpointer user_data,
                                                GDestroyNotify user_data_dnotify)
{
    GMarkupParseContext *ctx = (GMarkupParseContext *)calloc(1, sizeof(GMarkupParseContext));
    (void)flags;
    if (ctx != NULL) {
        ctx->parser = parser;
        ctx->user_data = user_data;
        ctx->user_data_dnotify = user_data_dnotify;
    }
    return ctx;
}

gboolean g_markup_parse_context_parse(GMarkupParseContext *context, const gchar *text,
                                     gssize text_len, GError **error)
{
    const gchar *p = text;
    const gchar *end;

    if (context == NULL || text == NULL)
        return FALSE;
    end = text + (text_len < 0 ? strlen(text) : (gsize)text_len);
    while (p < end) {
        if (*p == '<') {
            const gchar *close = p + 1;
            while (close < end && *close != '>')
                close++;
            if (close >= end)
                break;
            if (p + 1 < close && p[1] == '/') {
                gchar name[64];
                gsize len = (gsize)(close - (p + 2));
                if (len >= sizeof(name))
                    len = sizeof(name) - 1U;
                memcpy(name, p + 2, len);
                name[len] = '\0';
                g_strchomp(name);
                g_strstrip(name);
                if (context->parser->end_element != NULL)
                    context->parser->end_element(context, name, context->user_data, error);
            } else if (p + 1 < close && p[1] != '!' && p[1] != '?') {
                gchar name[64];
                const gchar *q = p + 1;
                const gchar *sp = q;
                const gchar *attr_names[16];
                const gchar *attr_values[16];
                gchar attr_name_buf[16][32];
                gchar attr_value_buf[16][64];
                guint n_attrs = 0;
                while (sp < close && *sp != ' ' && *sp != '\t')
                    sp++;
                {
                    gsize len = (gsize)(sp - q);
                    if (len >= sizeof(name))
                        len = sizeof(name) - 1U;
                    memcpy(name, q, len);
                    name[len] = '\0';
                }
                while (sp < close && n_attrs < 16) {
                    const gchar *ns;
                    const gchar *eq;
                    const gchar *vs;
                    gsize len;
                    while (sp < close && (*sp == ' ' || *sp == '\t'))
                        sp++;
                    if (sp >= close || *sp == '/')
                        break;
                    ns = sp;
                    while (sp < close && *sp != '=' && *sp != ' ' && *sp != '\t')
                        sp++;
                    eq = sp;
                    while (eq < close && *eq != '"' && *eq != '\'')
                        eq++;
                    if (eq >= close)
                        break;
                    {
                        gchar quote = *eq;
                        vs = eq + 1;
                        while (sp < close && *sp != quote)
                            sp++;
                    }
                    len = (gsize)(eq - ns);
                    if (len == 0)
                        break;
                    if (len >= sizeof(attr_name_buf[0]))
                        len = sizeof(attr_name_buf[0]) - 1U;
                    memcpy(attr_name_buf[n_attrs], ns, len);
                    attr_name_buf[n_attrs][len] = '\0';
                    len = (gsize)(sp - vs);
                    if (len >= sizeof(attr_value_buf[0]))
                        len = sizeof(attr_value_buf[0]) - 1U;
                    memcpy(attr_value_buf[n_attrs], vs, len);
                    attr_value_buf[n_attrs][len] = '\0';
                    attr_names[n_attrs] = attr_name_buf[n_attrs];
                    attr_values[n_attrs] = attr_value_buf[n_attrs];
                    n_attrs++;
                    sp++;
                }
                attr_names[n_attrs] = NULL;
                attr_values[n_attrs] = NULL;
                if (context->parser->start_element != NULL)
                    context->parser->start_element(context, name, attr_names, attr_values,
                                                   context->user_data, error);
            }
            p = close + 1;
        } else {
            const gchar *lt = p;
            while (lt < end && *lt != '<')
                lt++;
            if (lt > p && context->parser->text != NULL)
                context->parser->text(context, p, (gsize)(lt - p), context->user_data, error);
            p = lt;
        }
    }
    return TRUE;
}

gboolean g_markup_parse_context_end_parse(GMarkupParseContext *context, GError **error)
{
    (void)context;
    (void)error;
    return TRUE;
}

void g_markup_parse_context_free(GMarkupParseContext *context)
{
    if (context == NULL)
        return;
    if (context->user_data_dnotify != NULL)
        context->user_data_dnotify(context->user_data);
    free(context);
}

/* ---- GIO subset ---- */

#include <gio/gio.h>

struct _GFile { gsize g_type; guint ref_count; gchar *path; };
struct _GFileInfo { gsize g_type; guint ref_count; GFileType type; guint64 size; gchar *name; gpointer object; };
struct _GInputStream { gsize g_type; guint ref_count; gint fd; };
struct _GFileInputStream { gsize g_type; guint ref_count; gint fd; };
struct _GOutputStream { gsize g_type; guint ref_count; gint fd; };
struct _GFileOutputStream { gsize g_type; guint ref_count; gint fd; };
struct _GFileMonitor { gsize g_type; guint ref_count; };
struct _GSettings { gsize g_type; guint ref_count; gchar *schema; gchar *path; GHashTable *values; };
struct _GSettingsSchema { gsize g_type; guint ref_count; gchar *id; };
struct _GSettingsSchemaSource { gsize g_type; guint ref_count; };
struct _GCancellable { gsize g_type; guint ref_count; };
struct _GAppLaunchContext { gsize g_type; guint ref_count; };
struct _GTask {
    gsize g_type;
    guint ref_count;
    gpointer source_object;
    gpointer task_data;
    GDestroyNotify task_data_destroy;
    GCancellable *cancellable;
    gboolean has_error;
    gboolean bool_result;
    GError *error;
};
struct _GAppInfo { gsize g_type; guint ref_count; gchar *commandline; gchar *name; };

static gpointer gio_object_new(gsize size)
{
    gpointer obj = calloc(1, size);
    if (obj != NULL) {
        ((GObject *)obj)->g_type = G_TYPE_OBJECT;
        ((GObject *)obj)->ref_count = 1;
    }
    return obj;
}

GQuark g_io_error_quark(void)
{
    return g_quark_from_static_string("g-io-error-quark");
}

/* ---- GFile ---- */

GFile *g_file_new_for_path(const gchar *path)
{
    GFile *file = (GFile *)gio_object_new(sizeof(GFile));
    if (file != NULL)
        file->path = g_strdup(path);
    return file;
}

GFile *g_file_new_for_uri(const gchar *uri)
{
    if (uri != NULL && g_str_has_prefix(uri, "file://"))
        return g_file_new_for_path(uri + 7);
    return g_file_new_for_path(uri);
}

GFile *g_file_new_for_commandline_arg(const gchar *arg)
{
    return g_file_new_for_path(arg);
}

GFile *g_file_dup(GFile *file)
{
    if (file == NULL)
        return NULL;
    file->ref_count++;
    return file;
}

GFile *g_file_get_child(GFile *file, const gchar *name)
{
    return g_file_new_for_path(g_build_filename(file->path, name, NULL));
}

GFile *g_file_get_parent(GFile *file)
{
    gchar *dir;
    GFile *parent;
    if (file == NULL)
        return NULL;
    dir = g_path_get_dirname(file->path);
    parent = g_file_new_for_path(dir);
    free(dir);
    return parent;
}

gchar *g_file_get_path(GFile *file)
{
    return file != NULL ? g_strdup(file->path) : NULL;
}

gchar *g_file_get_uri(GFile *file)
{
    return file != NULL ? g_strconcat("file://", file->path, NULL) : NULL;
}

gchar *g_file_get_basename(GFile *file)
{
    return file != NULL ? g_path_get_basename(file->path) : NULL;
}

GFileInfo *g_file_query_info(GFile *file, const gchar *attributes,
                             GFileQueryInfoFlags flags, GCancellable *cancellable,
                             GError **error)
{
    struct stat st;
    GFileInfo *info;
    (void)attributes;
    (void)flags;
    (void)cancellable;
    if (file == NULL || stat(file->path, &st) < 0) {
        if (error != NULL)
            g_set_error(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND,
                        "Error when getting information for file \"%s\"",
                        file != NULL ? file->path : "(null)");
        return NULL;
    }
    info = (GFileInfo *)gio_object_new(sizeof(GFileInfo));
    if (info == NULL)
        return NULL;
    info->type = S_ISDIR(st.st_mode) ? G_FILE_TYPE_DIRECTORY :
                 S_ISREG(st.st_mode) ? G_FILE_TYPE_REGULAR : G_FILE_TYPE_SPECIAL;
    info->size = (guint64)st.st_size;
    info->name = g_path_get_basename(file->path);
    return info;
}

GFileInputStream *g_file_read(GFile *file, GCancellable *cancellable, GError **error)
{
    GFileInputStream *stream;
    int fd;
    (void)cancellable;
    if (file == NULL)
        return NULL;
    fd = open(file->path, O_RDONLY);
    if (fd < 0) {
        if (error != NULL)
            g_set_error(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND,
                        "Error opening file \"%s\"", file->path);
        return NULL;
    }
    stream = (GFileInputStream *)gio_object_new(sizeof(GFileInputStream));
    if (stream == NULL) {
        close(fd);
        return NULL;
    }
    stream->fd = fd;
    return stream;
}

GFileOutputStream *g_file_replace(GFile *file, const gchar *etag, gboolean make_backup,
                                  GFileCreateFlags flags, GCancellable *cancellable,
                                  GError **error)
{
    GFileOutputStream *stream;
    int fd;
    (void)etag;
    (void)make_backup;
    (void)flags;
    (void)cancellable;
    if (file == NULL)
        return NULL;
    fd = creat(file->path, 0644);
    if (fd < 0) {
        if (error != NULL)
            g_set_error(error, G_IO_ERROR, G_IO_ERROR_FAILED,
                        "Error creating file \"%s\"", file->path);
        return NULL;
    }
    stream = (GFileOutputStream *)gio_object_new(sizeof(GFileOutputStream));
    if (stream == NULL) {
        close(fd);
        return NULL;
    }
    stream->fd = fd;
    return stream;
}

gboolean g_file_load_contents(GFile *file, GCancellable *cancellable,
                              gchar **contents, gsize *length,
                              gchar **etag_out, GError **error)
{
    (void)cancellable;
    if (etag_out != NULL)
        *etag_out = NULL;
    return g_file_get_contents(file->path, contents, length, error);
}

gint g_file_open_tmp(const gchar *tmpl, gchar **name_used, GError **error)
{
    gchar *path = g_strdup(tmpl != NULL ? tmpl : "/tmp/gio-XXXXXX");
    gint fd = g_mkstemp(path);
    if (fd < 0) {
        if (error != NULL)
            g_set_error(error, G_IO_ERROR, G_IO_ERROR_FAILED, "Failed to open temporary file");
        free(path);
        return -1;
    }
    if (name_used != NULL)
        *name_used = path;
    else
        free(path);
    return fd;
}

GFileMonitor *g_file_monitor_file(GFile *file, gint flags, GCancellable *cancellable,
                                  GError **error)
{
    (void)file; (void)flags; (void)cancellable; (void)error;
    return (GFileMonitor *)gio_object_new(sizeof(GFileMonitor));
}

GFileMonitor *g_file_monitor_directory(GFile *file, gint flags, GCancellable *cancellable,
                                      GError **error)
{
    (void)file; (void)flags; (void)cancellable; (void)error;
    return (GFileMonitor *)gio_object_new(sizeof(GFileMonitor));
}

/* ---- GFileInfo ---- */

GFileType g_file_info_get_file_type(GFileInfo *info)
{
    return info != NULL ? info->type : G_FILE_TYPE_UNKNOWN;
}

guint64 g_file_info_get_attribute_uint64(GFileInfo *info, const gchar *attribute)
{
    if (info == NULL || attribute == NULL)
        return 0;
    if (strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_SIZE) == 0)
        return info->size;
    return 0;
}

gpointer g_file_info_get_attribute_object(GFileInfo *info, const gchar *attribute)
{
    (void)attribute;
    return info != NULL ? info->object : NULL;
}

gboolean g_file_info_has_attribute(GFileInfo *info, const gchar *attribute)
{
    if (info == NULL || attribute == NULL)
        return FALSE;
    return strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_TYPE) == 0 ||
           strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_NAME) == 0 ||
           strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_SIZE) == 0;
}

const gchar *g_file_info_get_attribute_string(GFileInfo *info, const gchar *attribute)
{
    if (info == NULL || attribute == NULL)
        return NULL;
    if (strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_NAME) == 0)
        return info->name;
    return NULL;
}

void g_file_info_set_file_type(GFileInfo *info, GFileType type)
{
    if (info != NULL)
        info->type = type;
}

void g_file_info_set_attribute_uint64(GFileInfo *info, const gchar *attribute, guint64 value)
{
    if (info != NULL && attribute != NULL && strcmp(attribute, G_FILE_ATTRIBUTE_STANDARD_SIZE) == 0)
        info->size = value;
}

/* ---- streams ---- */

gssize g_input_stream_read(GInputStream *stream, void *buffer, gsize count,
                           GCancellable *cancellable, GError **error)
{
    (void)cancellable;
    (void)error;
    if (stream == NULL || buffer == NULL)
        return -1;
    return (gssize)read(stream->fd, buffer, count);
}

gssize g_output_stream_write(GOutputStream *stream, const void *buffer, gsize count,
                             GCancellable *cancellable, GError **error)
{
    (void)cancellable;
    (void)error;
    if (stream == NULL || buffer == NULL)
        return -1;
    return (gssize)write(stream->fd, buffer, count);
}

gboolean g_seekable_seek(GSeekable *seekable, gint64 offset, gint type,
                         GCancellable *cancellable, GError **error)
{
    (void)cancellable;
    (void)error;
    if (seekable == NULL)
        return FALSE;
    return lseek(((GInputStream *)seekable)->fd, (off_t)offset, (int)type) >= 0;
}

/* ---- GSettings ---- */

GSettings *g_settings_new(const gchar *schema)
{
    GSettings *settings = (GSettings *)gio_object_new(sizeof(GSettings));
    if (settings != NULL) {
        settings->schema = g_strdup(schema);
        settings->values = g_hash_table_new_full(g_str_hash, g_str_equal, free, free);
    }
    return settings;
}

GSettings *g_settings_new_full(GSettingsSchema *schema, gpointer backend, const gchar *path)
{
    GSettings *settings;
    (void)backend;
    settings = g_settings_new(schema != NULL ? schema->id : "");
    if (settings != NULL && path != NULL) {
        free(settings->path);
        settings->path = g_strdup(path);
    }
    return settings;
}

GSettings *g_settings_new_with_path(const gchar *schema, const gchar *path)
{
    GSettings *settings = g_settings_new(schema);
    if (settings != NULL) {
        free(settings->path);
        settings->path = g_strdup(path);
    }
    return settings;
}

gboolean g_settings_get_boolean(GSettings *settings, const gchar *key)
{
    const gchar *v = settings != NULL ? g_hash_table_lookup(settings->values, key) : NULL;
    return v != NULL && (strcmp(v, "true") == 0 || strcmp(v, "1") == 0);
}

gchar *g_settings_get_string(GSettings *settings, const gchar *key)
{
    const gchar *v = settings != NULL ? g_hash_table_lookup(settings->values, key) : NULL;
    return g_strdup(v != NULL ? v : "");
}

gint g_settings_get_enum(GSettings *settings, const gchar *key)
{
    const gchar *v = settings != NULL ? g_hash_table_lookup(settings->values, key) : NULL;
    return v != NULL ? (gint)g_ascii_strtoll(v, NULL, 10) : 0;
}

gchar **g_settings_get_strv(GSettings *settings, const gchar *key)
{
    const gchar *v = settings != NULL ? g_hash_table_lookup(settings->values, key) : NULL;
    gchar **out;
    if (v == NULL || *v == '\0') {
        out = (gchar **)calloc(1, sizeof(gchar *));
        return out;
    }
    return g_strsplit(v, ";", 0);
}

GVariant *g_settings_get_default_value(GSettings *settings, const gchar *key)
{
    (void)settings;
    (void)key;
    return g_variant_new_string("");
}

GVariant *g_settings_get_user_value(GSettings *settings, const gchar *key)
{
    const gchar *v = settings != NULL ? g_hash_table_lookup(settings->values, key) : NULL;
    return v != NULL ? g_variant_new_string(v) : NULL;
}

gboolean g_settings_set_boolean(GSettings *settings, const gchar *key, gboolean value)
{
    if (settings == NULL)
        return FALSE;
    g_hash_table_insert(settings->values, g_strdup(key), g_strdup(value ? "true" : "false"));
    return TRUE;
}

gboolean g_settings_set_string(GSettings *settings, const gchar *key, const gchar *value)
{
    if (settings == NULL)
        return FALSE;
    g_hash_table_insert(settings->values, g_strdup(key), g_strdup(value));
    return TRUE;
}

gboolean g_settings_set_enum(GSettings *settings, const gchar *key, gint value)
{
    gchar buf[16];
    g_snprintf(buf, sizeof(buf), "%d", value);
    return g_settings_set_string(settings, key, buf);
}

gboolean g_settings_set_strv(GSettings *settings, const gchar *key, const gchar *const *value)
{
    gchar *joined = g_strjoinv(";", (gchar **)value);
    gboolean ok = g_settings_set_string(settings, key, joined);
    free(joined);
    return ok;
}

void g_settings_reset(GSettings *settings, const gchar *key)
{
    if (settings != NULL)
        g_hash_table_remove(settings->values, key);
}

void g_settings_revert(GSettings *settings) { (void)settings; }
void g_settings_delay(GSettings *settings) { (void)settings; }
void g_settings_apply(GSettings *settings) { (void)settings; }

static GSettingsSchemaSource default_schema_source = { G_TYPE_OBJECT, 1U };

GSettingsSchemaSource *g_settings_schema_source_get_default(void)
{
    return &default_schema_source;
}

GSettingsSchema *g_settings_schema_source_lookup(GSettingsSchemaSource *source,
                                                const gchar *schema_id,
                                                gboolean recursive)
{
    GSettingsSchema *schema;
    (void)source;
    (void)recursive;
    schema = (GSettingsSchema *)gio_object_new(sizeof(GSettingsSchema));
    if (schema != NULL)
        schema->id = g_strdup(schema_id);
    return schema;
}

void g_settings_schema_unref(GSettingsSchema *schema)
{
    if (schema == NULL)
        return;
    free(schema->id);
    free(schema);
}

gchar **g_settings_schema_list_keys(GSettingsSchema *schema)
{
    (void)schema;
    return (gchar **)calloc(1, sizeof(gchar *));
}

/* ---- GTask ---- */

GTask *g_task_new(gpointer source_object, GCancellable *cancellable,
                  GCallback callback, gpointer callback_data)
{
    GTask *task = (GTask *)gio_object_new(sizeof(GTask));
    (void)callback;
    (void)callback_data;
    if (task != NULL) {
        task->source_object = source_object;
        task->cancellable = cancellable;
    }
    return task;
}

gpointer g_task_get_task_data(GTask *task)
{
    return task != NULL ? task->task_data : NULL;
}

void g_task_set_task_data(GTask *task, gpointer task_data, GDestroyNotify task_data_destroy)
{
    if (task == NULL)
        return;
    if (task->task_data_destroy != NULL && task->task_data != NULL)
        task->task_data_destroy(task->task_data);
    task->task_data = task_data;
    task->task_data_destroy = task_data_destroy;
}

GCancellable *g_task_get_cancellable(GTask *task)
{
    return task != NULL ? task->cancellable : NULL;
}

void g_task_return_boolean(GTask *task, gboolean result)
{
    if (task != NULL)
        task->bool_result = result;
}

void g_task_return_error(GTask *task, GError *error)
{
    if (task == NULL) {
        g_error_free(error);
        return;
    }
    if (task->error != NULL)
        g_error_free(task->error);
    task->error = error;
    task->has_error = TRUE;
}

void g_task_return_new_error(GTask *task, GQuark domain, gint code, const gchar *format, ...)
{
    va_list args;
    gchar *message;
    va_start(args, format);
    message = g_strdup_vprintf(format, args);
    va_end(args);
    g_task_return_error(task, g_error_new_literal(domain, code, message));
    free(message);
}

gboolean g_task_propagate_boolean(GTask *task, GError **error)
{
    if (task == NULL)
        return FALSE;
    if (task->has_error) {
        if (error != NULL)
            *error = task->error;
        else
            g_error_free(task->error);
        task->error = NULL;
        return FALSE;
    }
    return task->bool_result;
}

/* ---- application / misc ---- */

gint g_application_run(GApplication *application, int argc, char **argv)
{
    (void)application;
    (void)argc;
    (void)argv;
    return 0;
}

GAppInfo *g_app_info_create_from_commandline(const gchar *commandline,
                                             const gchar *application_name,
                                             gint flags, GError **error)
{
    GAppInfo *info;
    (void)flags;
    (void)error;
    info = (GAppInfo *)gio_object_new(sizeof(GAppInfo));
    if (info != NULL) {
        info->commandline = g_strdup(commandline);
        info->name = g_strdup(application_name);
    }
    return info;
}

gboolean g_app_info_launch(GAppInfo *appinfo, gpointer files,
                           GAppLaunchContext *context, GError **error)
{
    (void)files;
    (void)context;
    if (appinfo == NULL || appinfo->commandline == NULL)
        return FALSE;
    return g_spawn_command_line_async(appinfo->commandline, error);
}

gchar *g_content_type_guess(const gchar *filename, const guchar *data,
                            gsize data_size, gboolean *result_uncertain)
{
    (void)data;
    (void)data_size;
    if (result_uncertain != NULL)
        *result_uncertain = TRUE;
    if (filename != NULL) {
        if (g_str_has_suffix(filename, ".desktop")) return g_strdup("application/x-desktop");
        if (g_str_has_suffix(filename, ".png")) return g_strdup("image/png");
        if (g_str_has_suffix(filename, ".jpg") || g_str_has_suffix(filename, ".jpeg")) return g_strdup("image/jpeg");
        if (g_str_has_suffix(filename, ".txt")) return g_strdup("text/plain");
        if (g_str_has_suffix(filename, ".xml")) return g_strdup("application/xml");
    }
    return g_strdup("application/octet-stream");
}

gpointer g_initable_new(GType object_type, GCancellable *cancellable, GError **error,
                        const gchar *first_property_name, ...)
{
    gpointer object;
    va_list args;
    (void)cancellable;
    (void)error;
    va_start(args, first_property_name);
    object = g_object_new_valist(object_type, first_property_name, args);
    va_end(args);
    return object;
}

guint g_child_watch_add(GPid pid, void (*function)(GPid pid, gint status, gpointer data), gpointer data)
{
    (void)pid;
    (void)function;
    (void)data;
    return 0;
}

gchar **g_listenv(void)
{
    guint count = 0;
    guint i;
    gchar **out;
    if (environ == NULL)
        return (gchar **)calloc(1, sizeof(gchar *));
    while (environ[count] != NULL)
        count++;
    out = (gchar **)calloc(count + 1U, sizeof(gchar *));
    if (out == NULL)
        return NULL;
    for (i = 0; i < count; i++) {
        const gchar *eq = strchr(environ[i], '=');
        out[i] = eq != NULL ? g_strndup(environ[i], (gsize)(eq - environ[i]))
                            : g_strdup(environ[i]);
    }
    return out;
}

GType g_boxed_type_register_static(const gchar *name, gpointer boxed_copy, gpointer boxed_free)
{
    (void)name;
    (void)boxed_copy;
    (void)boxed_free;
    return G_TYPE_BOXED;
}

GInputStream *g_loadable_icon_load(GLoadableIcon *icon, gint size,
                                  gchar **type, GCancellable *cancellable,
                                  GError **error)
{
    (void)icon;
    (void)size;
    (void)cancellable;
    if (type != NULL)
        *type = NULL;
    if (error != NULL)
        g_set_error_literal(error, G_IO_ERROR, G_IO_ERROR_NOT_SUPPORTED,
                            "Icon loading not supported");
    return NULL;
}

GQuark g_markup_error_quark(void)
{
    return g_quark_from_static_string("g-markup-error-quark");
}

void g_cclosure_marshal_VOID__OBJECT(void)
{
}

gdouble g_strtod(const gchar *nptr, gchar **endptr)
{
    return g_ascii_strtod(nptr, endptr);
}

void g_cclosure_marshal_VOID__VOID(void)
{
}

/* ---- GSource wrappers over the main-context source table ---- */

struct _GSource {
    guint id;
};

GSource *g_timeout_source_new(guint interval)
{
    GSource *source = (GSource *)calloc(1, sizeof(GSource));
    if (source != NULL)
        source->id = add_source(interval, NULL, NULL);
    return source;
}

void g_source_set_callback(GSource *source, GSourceFunc func, gpointer data, GDestroyNotify notify)
{
    GMainContext *ctx = g_main_context_default();
    int i;
    (void)notify;
    if (source == NULL)
        return;
    for (i = 0; i < MAX_GLIB_SOURCES; i++) {
        if (ctx->sources[i].used && ctx->sources[i].id == source->id) {
            ctx->sources[i].fn = func;
            ctx->sources[i].data = data;
            return;
        }
    }
}

guint g_source_attach(GSource *source, GMainContext *context)
{
    (void)context;
    return source != NULL ? source->id : 0;
}

void g_source_unref(GSource *source)
{
    free(source);
}

void g_hash_table_iter_init(GHashTableIter *iter, GHashTable *hash_table)
{
    if (iter == NULL)
        return;
    iter->table = hash_table;
    iter->bucket = 0;
    iter->node = hash_table != NULL ? hash_table->buckets[0] : NULL;
}

gboolean g_hash_table_iter_next(GHashTableIter *iter, gpointer *key, gpointer *value)
{
    if (iter == NULL || iter->table == NULL)
        return FALSE;
    while (iter->node == NULL) {
        iter->bucket++;
        if (iter->bucket >= G_HASH_BUCKETS)
            return FALSE;
        iter->node = iter->table->buckets[iter->bucket];
    }
    if (key != NULL)
        *key = iter->node->key;
    if (value != NULL)
        *value = iter->node->value;
    iter->node = iter->node->next;
    return TRUE;
}
