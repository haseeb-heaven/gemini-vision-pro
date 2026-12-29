/* ReUnix project code; not part of original AT&T / Bell Labs Unix. */
/* Host guard for the SVR4.2 GTK chain: gdk-pixbuf must build its PNG loader
 * in (libpng + builtin_loaders=png) so raster PNG icons decode in the guest. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    long size;
    char *buf;

    if (f == NULL)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    size = ftell(f);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    buf = (char *)malloc((size_t)size + 1U);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1U, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[size] = '\0';
    fclose(f);
    return buf;
}

static int require_contains(const char *name, const char *text, const char *needle)
{
    if (strstr(text, needle) != NULL)
        return 1;
    fprintf(stderr, "FAIL svr4-png-loader-config: %s missing %s\n", name, needle);
    return 0;
}

static int require_absent(const char *name, const char *text, const char *needle)
{
    if (strstr(text, needle) == NULL)
        return 1;
    fprintf(stderr, "FAIL svr4-png-loader-config: %s still contains %s\n", name, needle);
    return 0;
}

int main(void)
{
    const char *root = REUNIX_SOURCE_DIR;
    char path[2048];
    char *script;
    char *manifest;
    int ok = 1;

    snprintf(path, sizeof(path), "%s/tools/w3/build-svr4-gtk.sh", root);
    script = read_file(path);
    if (script == NULL) {
        fprintf(stderr, "FAIL svr4-png-loader-config: cannot read %s\n", path);
        return 1;
    }
    ok &= require_contains("build-svr4-gtk.sh", script,
                           "-Dintrospection=disabled -Dpng=enabled -Djpeg=disabled "
                           "-Dtiff=disabled");
    ok &= require_contains("build-svr4-gtk.sh", script, "-Dbuiltin_loaders=png");
    ok &= require_absent("build-svr4-gtk.sh", script, "-Dbuiltin_loaders=none");
    ok &= require_contains("build-svr4-gtk.sh", script, "libpng) build_libpng ;;");
    ok &= require_contains("build-svr4-gtk.sh", script,
                           "fribidi libpng gdk-pixbuf atk harfbuzz pango gtk");
    ok &= require_contains("build-svr4-gtk.sh", script,
                           "Libs: -L${libdir} -lgdk_pixbuf-2.0 -lpng16 -lz");
    ok &= require_contains("build-svr4-gtk.sh", script,
                           "Libs: -L${libdir} -lpng16");
    ok &= require_contains("build-svr4-gtk.sh", script,
                           "Libs: -L${libdir} -lgtk-3 -lgdk-3 -latk-1.0 "
                           "-latk-bridge-2.0 -lcairo-gobject -lpangocairo-1.0 "
                           "-lpangoft2-1.0 -lpango-1.0 -lcairo -lgdk_pixbuf-2.0 -lpng16");
    free(script);

    snprintf(path, sizeof(path), "%s/tools/w3/sources.sha256", root);
    manifest = read_file(path);
    if (manifest == NULL) {
        fprintf(stderr, "FAIL svr4-png-loader-config: cannot read %s\n", path);
        return 1;
    }
    ok &= require_contains("sources.sha256", manifest, "libpng-1.6.43.tar.gz");
    free(manifest);

    if (!ok)
        return 1;
    printf("SVR4_PNG_LOADER_CONFIG_OK\n");
    return 0;
}
