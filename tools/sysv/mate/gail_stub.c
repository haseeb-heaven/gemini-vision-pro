/* ReUnix project code; not part of original Research Unix V7. */
#include <glib-object.h>
#include <gtk/gtk.h>
#include <pango/pango.h>
#include <libgail-util/gailtextutil.h>
#include <libgail-util/gailmisc.h>

GailTextUtil *gail_text_util_new(void) { return NULL; }
void gail_text_util_text_setup(GailTextUtil *textutil, const gchar *text) { (void)textutil; (void)text; }
void gail_text_util_buffer_setup(GailTextUtil *textutil, GtkTextBuffer *buffer) { (void)textutil; (void)buffer; }
gchar *gail_text_util_get_text(GailTextUtil *textutil, gpointer layout, GailOffsetType function, AtkTextBoundary boundary_type, gint offset, gint *start_offset, gint *end_offset)
{
    (void)textutil; (void)layout; (void)function; (void)boundary_type; (void)offset;
    if (start_offset != NULL) *start_offset = 0;
    if (end_offset != NULL) *end_offset = 0;
    return NULL;
}
gchar *gail_text_util_get_substring(GailTextUtil *textutil, gint start_pos, gint end_pos)
{
    (void)textutil; (void)start_pos; (void)end_pos;
    return NULL;
}
AtkAttributeSet *gail_misc_add_attribute(AtkAttributeSet *attrib_set, AtkTextAttribute attr, gchar *value)
{
    (void)attr; (void)value;
    return attrib_set;
}
AtkAttributeSet *gail_misc_layout_get_run_attributes(AtkAttributeSet *attrib_set, PangoLayout *layout, const gchar *text, gint offset, gint *start_offset, gint *end_offset)
{
    (void)layout; (void)text; (void)offset;
    if (start_offset != NULL) *start_offset = 0;
    if (end_offset != NULL) *end_offset = 0;
    return attrib_set;
}
AtkAttributeSet *gail_misc_get_default_attributes(AtkAttributeSet *attrib_set, PangoLayout *layout, GtkWidget *widget)
{
    (void)layout; (void)widget;
    return attrib_set;
}
void gail_misc_get_extents_from_pango_rectangle(GtkWidget *widget, PangoRectangle *char_rect, gint x_layout, gint y_layout, gint *x, gint *y, gint *width, gint *height, AtkCoordType coords)
{
    (void)widget; (void)char_rect; (void)x_layout; (void)y_layout; (void)coords;
    if (x != NULL) *x = 0;
    if (y != NULL) *y = 0;
    if (width != NULL) *width = 0;
    if (height != NULL) *height = 0;
}
gint gail_misc_get_index_at_point_in_layout(GtkWidget *widget, PangoLayout *layout, gint x_layout, gint y_layout, gint x, gint y, AtkCoordType coords)
{
    (void)widget; (void)layout; (void)x_layout; (void)y_layout; (void)x; (void)y; (void)coords;
    return 0;
}
