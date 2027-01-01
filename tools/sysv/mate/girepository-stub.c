/* ReUnix project code; not part of original Research Unix V7. */
/* Minimal libgirepository stub for the cross-built MATE editor/terminal.
 * The SVR4 guest has no GObject-Introspection typelibs; the upstream
 * gobject-introspection headers are present at compile time so libpeas 1.36
 * builds, and these entry points report "no introspection data". */
#include <stddef.h>
#include <girepository.h>

GIRepository *g_irepository_get_default(void)
{
    return NULL;
}

void g_irepository_prepend_search_path(const char *directory)
{
    (void)directory;
}

GITypelib *g_irepository_require(GIRepository *repository,
                                 const gchar *namespace_,
                                 const gchar *version,
                                 GIRepositoryLoadFlags flags,
                                 GError **error)
{
    (void)repository; (void)namespace_; (void)version; (void)flags;
    if (error != NULL)
        *error = NULL;
    return NULL;
}

GITypelib *g_irepository_require_private(GIRepository *repository,
                                         const gchar *typelib_dir,
                                         const gchar *namespace_,
                                         const gchar *version,
                                         GIRepositoryLoadFlags flags,
                                         GError **error)
{
    (void)repository; (void)typelib_dir; (void)namespace_;
    (void)version; (void)flags;
    if (error != NULL)
        *error = NULL;
    return NULL;
}

GIBaseInfo *g_irepository_find_by_gtype(GIRepository *repository, GType gtype)
{
    (void)repository; (void)gtype;
    return NULL;
}

void g_base_info_unref(GIBaseInfo *info)
{
    (void)info;
}

GIInfoType g_base_info_get_type(GIBaseInfo *info)
{
    (void)info;
    return GI_INFO_TYPE_INVALID;
}

gint g_callable_info_get_n_args(GICallableInfo *info)
{
    (void)info;
    return 0;
}

void g_callable_info_load_arg(GICallableInfo *info, gint n, GIArgInfo *arg)
{
    (void)info; (void)n;
    if (arg != NULL) {
        unsigned char *p = (unsigned char *)arg;
        unsigned int i;
        for (i = 0; i < sizeof(*arg); i++)
            p[i] = 0;
    }
}

void g_callable_info_load_return_type(GICallableInfo *info, GITypeInfo *type)
{
    (void)info;
    if (type != NULL) {
        unsigned char *p = (unsigned char *)type;
        unsigned int i;
        for (i = 0; i < sizeof(*type); i++)
            p[i] = 0;
    }
}

GIDirection g_arg_info_get_direction(GIArgInfo *info)
{
    (void)info;
    return GI_DIRECTION_IN;
}

void g_arg_info_load_type(GIArgInfo *info, GITypeInfo *type)
{
    (void)info;
    if (type != NULL) {
        unsigned char *p = (unsigned char *)type;
        unsigned int i;
        for (i = 0; i < sizeof(*type); i++)
            p[i] = 0;
    }
}

GITypeTag g_type_info_get_tag(GITypeInfo *info)
{
    (void)info;
    return GI_TYPE_TAG_VOID;
}

gboolean g_function_info_invoke(GIFunctionInfo *info,
                                const GIArgument *in_args,
                                int n_in_args,
                                const GIArgument *out_args,
                                int n_out_args,
                                GIArgument *return_value,
                                GError **error)
{
    (void)info; (void)in_args; (void)n_in_args;
    (void)out_args; (void)n_out_args; (void)return_value;
    if (error != NULL)
        *error = NULL;
    return FALSE;
}

GIFunctionInfo *g_object_info_find_method(GIObjectInfo *info, const gchar *name)
{
    (void)info; (void)name;
    return NULL;
}

GIFunctionInfo *g_interface_info_find_method(GIInterfaceInfo *info, const gchar *name)
{
    (void)info; (void)name;
    return NULL;
}
