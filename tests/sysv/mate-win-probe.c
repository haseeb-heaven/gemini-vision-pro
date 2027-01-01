/* ReUnix project code; not part of original AT&T Unix.
 * Minimal GTK 3 toplevel for the MATE panel applet test: opens a labelled
 * window with a distinct title and stays mapped for the requested time. */
#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    GtkWidget *win;
    GtkWidget *label;
    const char *title = "ReUnix Window";
    int hold_ms = 60000;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--title") == 0 && i + 1 < argc)
            title = argv[++i];
        else if (strcmp(argv[i], "--hold") == 0 && i + 1 < argc)
            hold_ms = atoi(argv[++i]);
    }
    gtk_init(&argc, &argv);
    win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win), title);
    gtk_window_set_default_size(GTK_WINDOW(win), 260, 120);
    label = gtk_label_new(title);
    gtk_container_add(GTK_CONTAINER(win), label);
    g_signal_connect(win, "destroy", G_CALLBACK(gtk_main_quit), NULL);
    gtk_widget_show_all(win);
    printf("REUNIX_WIN_READY title=%s\n", title);
    fflush(stdout);
    g_timeout_add(hold_ms, (GSourceFunc)gtk_main_quit, NULL);
    gtk_main();
    return 0;
}
