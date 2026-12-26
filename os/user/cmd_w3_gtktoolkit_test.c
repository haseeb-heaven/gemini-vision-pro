/* ReUnix project code; not part of original Research Unix V7. */
/* W3 SVR4.2 toolkit probe: real upstream gdk-pixbuf 2.42.10 and ATK 2.38.0
 * running on the AT&T SVR4.2 syscall backend inside UnixWare 1.0. */

#include <stdio.h>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <atk/atk.h>

int main(void)
{
    static const guchar pixels[16] = {
        0xff, 0x00, 0x00, 0xff, 0x00, 0xff, 0x00, 0xff,
        0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
    };
    GdkPixbuf *pixbuf;
    AtkObject *accessible;

    pixbuf = gdk_pixbuf_new_from_data(pixels, GDK_COLORSPACE_RGB, TRUE, 8, 2, 2, 8, NULL, NULL);
    if (pixbuf == NULL) {
        printf("REUNIX_W3_TOOLKIT_FAIL gdk-pixbuf\n");
        return 1;
    }
    printf("REUNIX_W3_GDKPIXBUF version=%d.%d.%d size=%dx%d channels=%d\n",
           gdk_pixbuf_major_version, gdk_pixbuf_minor_version, gdk_pixbuf_micro_version,
           gdk_pixbuf_get_width(pixbuf), gdk_pixbuf_get_height(pixbuf),
           gdk_pixbuf_get_n_channels(pixbuf));
    g_object_unref(pixbuf);

    printf("REUNIX_W3_ATK version=%d.%d.%d\n",
           atk_get_major_version(), atk_get_minor_version(), atk_get_micro_version());
    {
        GObject *obj = g_object_new(G_TYPE_OBJECT, NULL);
        accessible = atk_no_op_object_new(obj);
        if (accessible == NULL) {
            printf("REUNIX_W3_TOOLKIT_FAIL atk\n");
            return 1;
        }
        g_object_unref(accessible);
        g_object_unref(obj);
    }
    printf("REUNIX_W3_TOOLKIT_OK\n");
    fflush(stdout);
    return 0;
}
