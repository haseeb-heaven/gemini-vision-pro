/* ReUnix project code; not part of original Research Unix V7. */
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

GITypelib *g_irepository_require(GIRepository *repository, const char *namespace_,
                                 const char *version, GIRepositoryLoadFlags flags,
                                 GError **error)
{
    (void)repository; (void)namespace_; (void)version; (void)flags;
    if (error != NULL)
        *error = NULL;
    return NULL;
}

GITypelib *g_irepository_require_private(GIRepository *repository,
                                         const char *typelib_dir,
                                         const char *namespace_,
                                         const char *version,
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

GIDirection g_arg_info_get_direction(GIArgInfo *info)
{
    (void)info;
    return GI_DIRECTION_IN;
}

void g_arg_info_load_type(GIArgInfo *info, GITypeInfo *type)
{
    (void)info; (void)type;
}

GITypeTag g_type_info_get_tag(GITypeInfo *info)
{
    (void)info;
    return GI_TYPE_TAG_VOID;
}

GIFunctionInfo *g_object_info_find_method(GIObjectInfo *info, const char *name)
{
    (void)info; (void)name;
    return NULL;
}

GIInfoType g_base_info_get_type(GIBaseInfo *info)
{
    (void)info;
    return GI_INFO_TYPE_INVALID;
}

void g_base_info_unref(GIBaseInfo *info)
{
    (void)info;
}

gint g_callable_info_get_n_args(GICallableInfo *info)
{
    (void)info;
    return 0;
}

void g_callable_info_load_arg(GICallableInfo *info, gint n, GIArgInfo *arg)
{
    (void)info; (void)n; (void)arg;
}

void g_callable_info_load_return_type(GICallableInfo *info, GITypeInfo *type)
{
    (void)info; (void)type;
}

gboolean g_function_info_invoke(GIFunctionInfo *info, const GIArgument *in_args, int n_in_args,
                                const GIArgument *out_args, int n_out_args,
                                GIArgument *return_value, GError **error)
{
    (void)info; (void)in_args; (void)n_in_args; (void)out_args; (void)n_out_args;
    (void)return_value;
    if (error != NULL) *error = NULL;
    return FALSE;
}

GIFunctionInfo *g_interface_info_find_method(GIInterfaceInfo *info, const char *name)
{
    (void)info; (void)name;
    return NULL;
}
