/* ReUnix project code; not part of original Research Unix V7. */
/* W3 SVR4.2 GTK-chain probe: real upstream FreeType, Fontconfig, pixman and
 * Cairo running on the AT&T SVR4.2 syscall backend inside UnixWare 1.0. */

#include <stdio.h>
#include <string.h>

#include <ft2build.h>
#include FT_FREETYPE_H
#include <fontconfig/fontconfig.h>
#include <pixman.h>
#include <cairo.h>

int main(void)
{
    FT_Library ft = NULL;
    FT_Int major = 0;
    FT_Int minor = 0;
    FT_Int patch = 0;
    int fc_version = 0;
    uint32_t pix_out = 0;
    cairo_surface_t *cs;
    unsigned char *data;

    if (FT_Init_FreeType(&ft) != 0) {
        printf("REUNIX_W3_CHAIN_FAIL freetype init\n");
        return 1;
    }
    FT_Library_Version(ft, &major, &minor, &patch);
    printf("REUNIX_W3_FREETYPE version=%d.%d.%d\n", major, minor, patch);

    fc_version = FcGetVersion();
    if (!FcInit()) {
        printf("REUNIX_W3_CHAIN_FAIL fontconfig init\n");
        return 1;
    }
    printf("REUNIX_W3_FONTCONFIG version=%d.%d.%d\n",
           fc_version / 10000, (fc_version / 100) % 100, fc_version % 100);
    FcFini();

    {
        pixman_image_t *img = pixman_image_create_bits(PIXMAN_a8r8g8b8, 4, 4, NULL, 4 * 4);
        pixman_color_t color;
        if (img == NULL) {
            printf("REUNIX_W3_CHAIN_FAIL pixman image\n");
            return 1;
        }
        color.red = 0xffff;
        color.green = 0x0000;
        color.blue = 0x0000;
        color.alpha = 0xffff;
        pixman_image_fill_rectangles(PIXMAN_OP_SRC, img, &color, 1,
                                     &(pixman_rectangle16_t){0, 0, 4, 4});
        memcpy(&pix_out, pixman_image_get_data(img), 4);
        pixman_image_unref(img);
    }
    printf("REUNIX_W3_PIXMAN pixel=0x%08x\n", (unsigned)pix_out);

    cs = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 16, 16);
    if (cairo_surface_status(cs) != CAIRO_STATUS_SUCCESS) {
        printf("REUNIX_W3_CHAIN_FAIL cairo surface\n");
        return 1;
    }
    {
        cairo_t *cr = cairo_create(cs);
        cairo_set_source_rgb(cr, 1.0, 0.0, 0.0);
        cairo_paint(cr);
        cairo_destroy(cr);
    }
    cairo_surface_flush(cs);
    data = cairo_image_surface_get_data(cs);
    memcpy(&pix_out, data, 4);
    printf("REUNIX_W3_CAIRO version=%s pixel=0x%08x stride=%d\n",
           cairo_version_string(), (unsigned)pix_out, cairo_image_surface_get_stride(cs));
    cairo_surface_destroy(cs);

    FT_Done_FreeType(ft);
    printf("REUNIX_W3_CHAIN_OK\n");
    fflush(stdout);
    return 0;
}
