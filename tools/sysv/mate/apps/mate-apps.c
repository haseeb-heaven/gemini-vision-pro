/*
 * ReUnix MATE hybrid applications: UNote, UDrive, UCalculator, UTerminal,
 * UFiles and UEditor.
 *
 * Plain C front-ends with ORIGINAL / MODERN / HYBRID provenance labels that
 * drive the original AT&T UNIX System V tools. The same source is compiled
 * once per application with -DMATE_APP_<NAME>. The GTK 3 window is optional
 * (REUNIX_HAVE_GTK); without it the binary still answers --label/--about and
 * the headless --cli operations.
 *
 * ReUnix project code; not part of original AT&T Unix.
 */

#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>

#ifdef REUNIX_HAVE_GTK
#include <gtk/gtk.h>
#endif

#define MATE_FIELD_MAX 3
#define MATE_OP_MAX    8
#define MATE_BUF_MAX   2048

struct MateApp;

typedef int (*MateOpFn)(const char *fields[], char *out, size_t cap,
                        int *exit_code);

struct MateFieldDef {
    const char *label;
    const char *initial;
};

struct MateOpDef {
    const char *button;
    const char *cli;
    MateOpFn run;
};

struct MateApp {
    const char *name;
    const char *provenance;
    const char *title;
    const char *summary;
    const char *about;
    const char *tools_line;
    int nfields;
    const struct MateFieldDef *fields;
    int nops;
    const struct MateOpDef *ops;
};

/* ---------------------------------------------------------------- helpers */

static void mate_root_path(const char *abs, char *buf, size_t cap)
{
    const char *root = getenv("REUNIX_TOOL_ROOT");
    if (!root)
        root = "";
    snprintf(buf, cap, "%s%s", root, abs);
}

static const char *mate_fail_stage = "none";

static int mate_write_all(int fd, const char *text, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, text + done, len - done);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

static int mate_append(char *out, size_t cap, size_t *used, const char *text)
{
    size_t n;
    if (!text)
        return 0;
    n = strlen(text);
    if (*used + n + 1 > cap)
        return -1;
    memcpy(out + *used, text, n);
    *used += n;
    out[*used] = '\0';
    return 0;
}

/*
 * Run tool_abs (already rooted) with args, feeding stdin_text when non-NULL
 * and capturing stdout+stderr together in out.
 */
static int mate_run_tool(const char *tool_abs, const char *const args[],
                         const char *stdin_text, char *out, size_t cap,
                         int *exit_code)
{
    int inpipe[2];
    int outpipe[2];
    pid_t pid;
    size_t used = 0;
    char buf[512];
    int n;
    int status;
    int i;
    int tries;
    char *argv[10];

    if (out && cap > 0)
        out[0] = '\0';
    if (exit_code)
        *exit_code = -1;
    if (pipe(inpipe) != 0) {
        mate_fail_stage = "pipe-in";
        return -1;
    }
    if (pipe(outpipe) != 0) {
        mate_fail_stage = "pipe-out";
        close(inpipe[0]);
        close(inpipe[1]);
        return -1;
    }
    for (tries = 0; tries < 50; tries++) {
        pid = fork();
        if (pid >= 0)
            break;
        if (errno != EAGAIN)
            break;
        usleep(100000);
    }
    if (pid < 0) {
        mate_fail_stage = "fork";
        close(inpipe[0]);
        close(inpipe[1]);
        close(outpipe[0]);
        close(outpipe[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(inpipe[0], 0);
        close(inpipe[0]);
        close(inpipe[1]);
        dup2(outpipe[1], 1);
        dup2(outpipe[1], 2);
        close(outpipe[0]);
        close(outpipe[1]);
        argv[0] = (char *)tool_abs;
        for (i = 0; args && args[i] && i < 8; i++)
            argv[i + 1] = (char *)args[i];
        argv[i + 1] = NULL;
        execv(tool_abs, argv);
        _exit(127);
    }
    close(inpipe[0]);
    close(outpipe[1]);
    if (stdin_text)
        mate_write_all(inpipe[1], stdin_text, strlen(stdin_text));
    close(inpipe[1]);
    while ((n = (int)read(outpipe[0], buf, sizeof(buf))) > 0) {
        if (out && used + (size_t)n < cap) {
            memcpy(out + used, buf, (size_t)n);
            used += (size_t)n;
            out[used] = '\0';
        }
    }
    close(outpipe[0]);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
        ;
    if (exit_code)
        *exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return 0;
}

static int mate_tool_op(const char *tool_abs, const char *const args[],
                        const char *stdin_text, char *out, size_t cap,
                        int *exit_code)
{
    char toolbuf[1024];
    char extra[64];
    size_t used;

    mate_root_path(tool_abs, toolbuf, sizeof(toolbuf));
    if (access(toolbuf, X_OK) != 0) {
        snprintf(out, cap, "Original AT&T Unix tool not found: %s\n", toolbuf);
        *exit_code = 127;
        return 0;
    }
    if (mate_run_tool(toolbuf, args, stdin_text, out, cap, exit_code) != 0) {
        int saved = errno;
        snprintf(out, cap, "Failed to launch %s (%s errno %d)\n",
                 toolbuf, mate_fail_stage, saved);
        *exit_code = 126;
        return 0;
    }
    used = strlen(out);
    if (used > 0 && out[used - 1] != '\n' && used + 1 < cap) {
        out[used++] = '\n';
        out[used] = '\0';
    }
    snprintf(extra, sizeof(extra), "[exit %d]\n",
             exit_code ? *exit_code : -1);
    mate_append(out, cap, &used, extra);
    return 0;
}

static void mate_sanitize(const char *src, char *dst, size_t cap)
{
    size_t i;
    size_t j = 0;
    if (!src)
        src = "";
    for (i = 0; src[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\n' || c == '\r' || c == '\t')
            c = ' ';
        dst[j++] = (char)c;
    }
    dst[j] = '\0';
}

/* --------------------------------------------------------------- UNote */

#if defined(MATE_APP_UNOTE)

static int note_list(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[2];
    if (access(fields[0], R_OK) != 0) {
        snprintf(out, cap, "No notes file yet: %s\n[exit 0]\n", fields[0]);
        *ec = 0;
        return 0;
    }
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/ed", args, "1,$p\nq\n", out, cap, ec);
}

static int note_add(const char *fields[], char *out, size_t cap, int *ec)
{
    char clean[1024];
    char script[1200];
    const char *args[2];

    mate_sanitize(fields[1], clean, sizeof(clean));
    if (clean[0] == '\0') {
        snprintf(out, cap, "Enter a note first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    snprintf(script, sizeof(script), "a\n%s\n.\nw\nq\n", clean);
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/ed", args, script, out, cap, ec);
}

static int note_clear(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[2];

    if (access(fields[0], R_OK) != 0) {
        snprintf(out, cap, "No notes to clear.\n[exit 0]\n");
        *ec = 0;
        return 0;
    }
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/ed", args, "1,$d\nw\nq\n", out, cap, ec);
}

static const struct MateFieldDef note_fields[] = {
    { "Notes file", "/tmp/reunix-notes.txt" },
    { "Note text", "" }
};
static const struct MateOpDef note_ops[] = {
    { "List Notes", "list", note_list },
    { "Add Note", "add", note_add },
    { "Clear Notes", "clear", note_clear }
};
static const struct MateApp note_app = {
    "UNote", "HYBRID",
    "[HYBRID] UNote - C11 front-end + AT&T System V /usr/bin/ed",
    "Notes edited and stored by the original AT&T UNIX System V /usr/bin/ed.",
    "UNote - HYBRID application\n\n"
    "Front-end: ReUnix C11 GTK 3 window (plain C, no C++).\n"
    "Original tool: AT&T UNIX System V /usr/bin/ed.\n\n"
    "Every note is appended, listed and cleared by the original /usr/bin/ed\n"
    "binary through a pipe; the note file is ed's own file on disk.",
    "ed",
    (int)(sizeof(note_fields) / sizeof(note_fields[0])), note_fields,
    (int)(sizeof(note_ops) / sizeof(note_ops[0])), note_ops
};

#endif

/* --------------------------------------------------------------- UDrive */

#if defined(MATE_APP_UDRIVE)

static int drive_list(const char *fields[], char *out, size_t cap, int *ec)
{
    (void)fields;
    return mate_tool_op("/usr/bin/df", NULL, NULL, out, cap, ec);
}

static int drive_usage(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[3];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a path first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = "-s";
    args[1] = fields[0];
    args[2] = NULL;
    return mate_tool_op("/usr/bin/du", args, NULL, out, cap, ec);
}

static const struct MateFieldDef drive_fields[] = {
    { "Path", "/" }
};
static const struct MateOpDef drive_ops[] = {
    { "List Drives", "drives", drive_list },
    { "Disk Usage", "usage", drive_usage }
};
static const struct MateApp drive_app = {
    "UDrive", "HYBRID",
    "[HYBRID] UDrive - C11 front-end + AT&T System V df/du",
    "Filesystem and disk usage reported by the original AT&T System V df and du.",
    "UDrive - HYBRID application\n\n"
    "Front-end: ReUnix C11 GTK 3 window (plain C, no C++).\n"
    "Original tools: AT&T UNIX System V /usr/bin/df and /usr/bin/du.\n\n"
    "The drive list is produced by the original /usr/bin/df and disk usage by\n"
    "/usr/bin/du -s; UDrive only collects the path and shows the output.",
    "df, du",
    (int)(sizeof(drive_fields) / sizeof(drive_fields[0])), drive_fields,
    (int)(sizeof(drive_ops) / sizeof(drive_ops[0])), drive_ops
};

#endif

/* ---------------------------------------------------------- UCalculator */

#if defined(MATE_APP_UCALCULATOR)

static int calc_eval(const char *fields[], char *out, size_t cap, int *ec)
{
    char bc_path[1024];
    char script[1024];
    const char *clean;

    clean = fields[0];
    if (!clean || clean[0] == '\0') {
        snprintf(out, cap, "Enter an expression first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    mate_root_path("/usr/bin/bc", bc_path, sizeof(bc_path));
    if (access(bc_path, X_OK) == 0) {
        snprintf(script, sizeof(script), "%s\n", clean);
        return mate_tool_op("/usr/bin/bc", NULL, script, out, cap, ec);
    }
    snprintf(script, sizeof(script), "%s p\nq\n", clean);
    return mate_tool_op("/usr/bin/dc", NULL, script, out, cap, ec);
}

static const struct MateFieldDef calc_fields[] = {
    { "Expression", "2 3 +" }
};
static const struct MateOpDef calc_ops[] = {
    { "Evaluate", "eval", calc_eval }
};
static const struct MateApp calc_app = {
    "UCalculator", "HYBRID",
    "[HYBRID] UCalculator - C11 front-end + AT&T System V bc/dc",
    "Arithmetic evaluated by the original AT&T System V /usr/bin/bc or /usr/bin/dc.",
    "UCalculator - HYBRID application\n\n"
    "Front-end: ReUnix C11 GTK 3 window (plain C, no C++).\n"
    "Original tools: AT&T UNIX System V /usr/bin/bc (preferred) and /usr/bin/dc.\n\n"
    "Expressions are passed to the original bc calculator (dc if bc is absent)\n"
    "through a pipe and the tool's own result is shown.",
    "bc, dc",
    (int)(sizeof(calc_fields) / sizeof(calc_fields[0])), calc_fields,
    (int)(sizeof(calc_ops) / sizeof(calc_ops[0])), calc_ops
};

#endif

/* ----------------------------------------------------------- UTerminal */

#if defined(MATE_APP_UTERMINAL)

#ifdef REUNIX_HAVE_GTK

struct MateTerm {
    GtkWidget *win;
    GtkWidget *view;
    GtkTextBuffer *buf;
    int to_shell;
    int from_shell;
    pid_t child;
    int painted_printed;
    int line_len;
    char line[512];
};

static void mate_term_scroll(struct MateTerm *t)
{
    GtkTextIter end;
    GtkTextMark *mark;

    gtk_text_buffer_get_end_iter(t->buf, &end);
    mark = gtk_text_buffer_get_mark(t->buf, "term-end");
    if (!mark)
        mark = gtk_text_buffer_create_mark(t->buf, "term-end", &end, FALSE);
    else
        gtk_text_buffer_move_mark(t->buf, mark, &end);
    gtk_text_view_scroll_mark_onscreen(GTK_TEXT_VIEW(t->view), mark);
}

static void mate_term_insert_raw(struct MateTerm *t, const char *data, gint len)
{
    GtkTextIter end;

    if (len <= 0)
        return;
    gtk_text_buffer_get_end_iter(t->buf, &end);
    gtk_text_buffer_insert(t->buf, &end, data, len);
    mate_term_scroll(t);
}

static void mate_term_append(struct MateTerm *t, const char *data, size_t len)
{
    char *clean = (char *)malloc(len + 1);
    size_t i = 0;
    size_t j = 0;

    if (!clean)
        return;
    while (i < len) {
        unsigned char c = (unsigned char)data[i];
        if (c == 0x1b) {
            i++;
            if (i < len && data[i] == '[') {
                i++;
                while (i < len &&
                       !((unsigned char)data[i] >= 0x40 &&
                         (unsigned char)data[i] <= 0x7e))
                    i++;
                if (i < len)
                    i++;
            } else if (i < len) {
                i++;
            }
            continue;
        }
        if (c == '\r') {
            i++;
            continue;
        }
        if (c == '\b') {
            GtkTextIter end;
            gtk_text_buffer_get_end_iter(t->buf, &end);
            if (gtk_text_iter_get_offset(&end) > 0) {
                gtk_text_iter_backward_char(&end);
                gtk_text_buffer_backspace(t->buf, &end, TRUE, TRUE);
            }
            i++;
            continue;
        }
        if (c == 0x07) {
            i++;
            continue;
        }
        clean[j++] = (char)c;
        i++;
    }
    if (j > 0) {
        mate_term_insert_raw(t, clean, (gint)j);
    }
    free(clean);
}

static gboolean mate_term_io(GIOChannel *src, GIOCondition cond, gpointer data)
{
    struct MateTerm *t = (struct MateTerm *)data;
    char buf[512];
    ssize_t n;

    (void)src;
    (void)cond;
    n = read(t->from_shell, buf, sizeof(buf));
    if (n > 0) {
        mate_term_append(t, buf, (size_t)n);
        return TRUE;
    }
    if (n < 0 && errno == EINTR)
        return TRUE;
    return FALSE;
}

static char mate_term_scan_char(int scan, int shift)
{
    static const char plain[64] = {
        0, 0, '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=',
        0, 0,
        'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', 0, 0,
        'a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', '\'', '`', 0, '\\',
        'z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.', '/', 0, '*', 0, ' ',
        0, 0, 0, 0, 0, 0
    };
    static const char shifted[64] = {
        0, 0, '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+',
        0, 0,
        'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', 0, 0,
        'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~', 0, '|',
        'Z', 'X', 'C', 'V', 'B', 'N', 'M', '<', '>', '?', 0, '*', 0, ' ',
        0, 0, 0, 0, 0, 0
    };

    if (scan < 0 || scan >= 64)
        return 0;
    return shift ? shifted[scan] : plain[scan];
}

static gboolean mate_term_key(GtkWidget *w, GdkEventKey *ev, gpointer data)
{
    struct MateTerm *t = (struct MateTerm *)data;
    gunichar uc;

    (void)w;
    if (t->to_shell < 0)
        return TRUE;
    switch (ev->keyval) {
    case GDK_KEY_Return:
    case GDK_KEY_KP_Enter:
        mate_term_insert_raw(t, "\n", 1);
        t->line[t->line_len++] = '\n';
        (void)write(t->to_shell, t->line, (size_t)t->line_len);
        t->line_len = 0;
        return TRUE;
    case GDK_KEY_BackSpace:
        if (t->line_len > 0) {
            GtkTextIter end;
            t->line_len--;
            gtk_text_buffer_get_end_iter(t->buf, &end);
            if (gtk_text_iter_get_offset(&end) > 0) {
                gtk_text_iter_backward_char(&end);
                gtk_text_buffer_backspace(t->buf, &end, TRUE, TRUE);
            }
            mate_term_scroll(t);
        }
        return TRUE;
    case GDK_KEY_Tab:
        if (t->line_len < 510)
            t->line[t->line_len++] = '\t';
        mate_term_insert_raw(t, "\t", 1);
        return TRUE;
    case GDK_KEY_Escape:
        return TRUE;
    default: {
        char ch;
        if (ev->state & (GDK_CONTROL_MASK | GDK_MOD1_MASK))
            return TRUE;
        ch = mate_term_scan_char((int)ev->hardware_keycode - 8,
                                 (ev->state & GDK_SHIFT_MASK) != 0);
        if (ch == 0) {
            uc = gdk_keyval_to_unicode(ev->keyval);
            if (uc >= 0x20 && uc < 0x7f)
                ch = (char)uc;
        }
        if (ch != 0 && t->line_len < 510) {
            t->line[t->line_len++] = ch;
            mate_term_insert_raw(t, &ch, 1);
        }
        return TRUE;
    }
    }
}

static gboolean mate_term_map(GtkWidget *w, GdkEvent *event, gpointer data)
{
    struct MateTerm *t = (struct MateTerm *)data;

    (void)w;
    (void)event;
    if (t->line_len < 500)
        mate_term_insert_raw(t, "$ ", 2);
    return FALSE;
}

static gboolean mate_term_draw(GtkWidget *w, cairo_t *cr, gpointer data)
{
    struct MateTerm *t = (struct MateTerm *)data;

    (void)w;
    (void)cr;
    if (!t->painted_printed) {
        t->painted_printed = 1;
        fputs("REUNIX_MATE_HYBRID_WINDOW_PAINTED\n", stdout);
        fflush(stdout);
    }
    return FALSE;
}

static void mate_term_destroy(GtkWidget *w, gpointer data)
{
    struct MateTerm *t = (struct MateTerm *)data;

    (void)w;
    if (t->child > 0) {
        kill(t->child, SIGHUP);
        t->child = -1;
    }
    if (t->to_shell >= 0) {
        close(t->to_shell);
        t->to_shell = -1;
    }
    if (t->from_shell >= 0) {
        close(t->from_shell);
        t->from_shell = -1;
    }
    gtk_main_quit();
}

static int mate_terminal_run(void)
{
    struct MateTerm *t;
    GtkWidget *win;
    GtkWidget *scroller;
    GtkWidget *view;
    GtkTextBuffer *buf;
    GtkCssProvider *css;
    GtkSettings *gs;
    char *theme_name = NULL;
    char *icon_theme = NULL;
    GIOChannel *chan;
    int in_pipe[2];
    int out_pipe[2];
    pid_t pid;
    char *argv[3];

    t = (struct MateTerm *)calloc(1, sizeof(*t));
    if (!t)
        return 1;
    t->to_shell = -1;
    t->from_shell = -1;

    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
        fprintf(stderr, "UTerminal: pipe failed (errno %d)\n", errno);
        free(t);
        return 1;
    }
    pid = fork();
    if (pid == 0) {
        char *shargv[2];
        dup2(in_pipe[0], 0);
        dup2(out_pipe[1], 1);
        dup2(out_pipe[1], 2);
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(out_pipe[0]);
        close(out_pipe[1]);
        shargv[0] = "/bin/sh";
        shargv[1] = NULL;
        execv("/bin/sh", shargv);
        _exit(127);
    }
    if (pid < 0) {
        fprintf(stderr, "UTerminal: fork failed (errno %d)\n", errno);
        free(t);
        return 1;
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    t->child = pid;
    t->to_shell = in_pipe[1];
    t->from_shell = out_pipe[0];

    win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win),
        "[HYBRID] UTerminal - MATE terminal + AT&T System V /bin/sh");
    gtk_window_set_icon_name(GTK_WINDOW(win), "utilities-terminal");
    gtk_window_set_default_size(GTK_WINDOW(win), 700, 440);
    gtk_window_move(GTK_WINDOW(win), 40, 40);

    scroller = gtk_scrolled_window_new(NULL, NULL);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroller),
                                   GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(view), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(view), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(view), GTK_WRAP_CHAR);
    gtk_container_add(GTK_CONTAINER(scroller), view);
    gtk_container_add(GTK_CONTAINER(win), scroller);
    buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(view));
    t->win = win;
    t->view = view;
    t->buf = buf;

    css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css,
        "textview { background-color: #10161e; color: #e6edf3;"
        " font-family: 'DejaVu Sans Mono', monospace; font-size: 10pt; }\n",
        -1, NULL);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(), GTK_STYLE_PROVIDER(css),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);

    g_signal_connect(win, "destroy", G_CALLBACK(mate_term_destroy), t);
    g_signal_connect(win, "key-press-event", G_CALLBACK(mate_term_key), t);
    g_signal_connect(view, "key-press-event", G_CALLBACK(mate_term_key), t);
    g_signal_connect_after(win, "draw", G_CALLBACK(mate_term_draw), t);
    g_signal_connect(win, "map-event", G_CALLBACK(mate_term_map), t);
    gtk_widget_show_all(win);
    gtk_widget_grab_focus(view);

    gs = gtk_settings_get_for_screen(gtk_widget_get_screen(win));
    g_object_get(gs, "gtk-theme-name", &theme_name,
                 "gtk-icon-theme-name", &icon_theme, NULL);
    printf("REUNIX_MATE_HYBRID_THEME=%s\n", theme_name ? theme_name : "(unset)");
    printf("REUNIX_MATE_HYBRID_ICON_THEME=%s\n", icon_theme ? icon_theme : "(unset)");
    printf("REUNIX_MATE_HYBRID_ICON=utilities-terminal %s\n",
           gtk_icon_theme_has_icon(gtk_icon_theme_get_default(),
                                   "utilities-terminal") ? "FOUND" : "MISSING");
    printf("REUNIX_MATE_UTERMINAL_SHELL=/bin/sh\n");
    fflush(stdout);
    g_free(theme_name);
    g_free(icon_theme);

    chan = g_io_channel_unix_new(t->from_shell);
    g_io_add_watch(chan, (GIOCondition)(G_IO_IN | G_IO_HUP | G_IO_ERR
                                        | G_IO_NVAL),
                   mate_term_io, t);
    (void)argv;
    gtk_main();
    return 0;
}

#endif /* REUNIX_HAVE_GTK */

static int resident_file(const char *abs)
{
    char path[1024];
    mate_root_path(abs, path, sizeof(path));
    return access(path, X_OK) == 0;
}

static int terminal_open(const char *fields[], char *out, size_t cap, int *ec)
{
    char term[1024];
    char shell[1024];
    const char *term_abs;
    pid_t pid;

    (void)fields;
    if (resident_file("/usr/local/mate/bin/mate-terminal"))
        term_abs = "/usr/local/mate/bin/mate-terminal";
    else if (resident_file("/usr/X/bin/xterm"))
        term_abs = "/usr/X/bin/xterm";
    else {
        snprintf(out, cap,
                 "No terminal emulator found (mate-terminal or xterm).\n"
                 "[exit 1]\n");
        *ec = 1;
        return 0;
    }
    mate_root_path(term_abs, term, sizeof(term));
    mate_root_path("/bin/sh", shell, sizeof(shell));
    pid = fork();
    if (pid == 0) {
        if (strstr(term_abs, "mate-terminal")) {
            char *argv[5];
            argv[0] = term;
            argv[1] = "-e";
            argv[2] = shell;
            argv[3] = NULL;
            argv[4] = NULL;
            execv(term, argv);
        } else {
            char title[160];
            char *argv[8];
            snprintf(title, sizeof(title),
                     "[HYBRID] UTerminal - %s + AT&T System V /bin/sh", term_abs);
            argv[0] = term;
            argv[1] = "-T";
            argv[2] = title;
            argv[3] = "-e";
            argv[4] = shell;
            argv[5] = NULL;
            argv[6] = NULL;
            argv[7] = NULL;
            execv(term, argv);
        }
        _exit(127);
    }
    snprintf(out, cap,
             "Launched %s running the original AT&T System V /bin/sh.\n[exit 0]\n",
             term_abs);
    *ec = 0;
    return 0;
}

static const struct MateOpDef terminal_ops[] = {
    { "Open Terminal", "open", terminal_open }
};
static const struct MateApp terminal_app = {
    "UTerminal", "HYBRID",
    "[HYBRID] UTerminal - MATE terminal + AT&T System V /bin/sh",
    "Terminal window running the original AT&T UNIX System V /bin/sh.",
    "UTerminal - HYBRID application\n\n"
    "Modern layer: MATE Terminal (or the AT&T System V xterm).\n"
    "Original tool: AT&T UNIX System V /bin/sh.\n\n"
    "The terminal emulator supplies the window and runs the original System V\n"
    "shell as the shell process.",
    "mate-terminal, xterm, /bin/sh",
    0, NULL,
    (int)(sizeof(terminal_ops) / sizeof(terminal_ops[0])), terminal_ops
};

#endif

/* --------------------------------------------------------------- UFiles */

#if defined(MATE_APP_UFILES)

static int files_list(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[4];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a path first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = "-l";
    args[1] = fields[0];
    args[2] = NULL;
    return mate_tool_op("/usr/bin/ls", args, NULL, out, cap, ec);
}

static int files_two_arg_op(const char *tool_abs, const char *fields[],
                            char *out, size_t cap, int *ec, const char *what)
{
    const char *args[4];
    if (!fields[0] || fields[0][0] == '\0' ||
        !fields[1] || fields[1][0] == '\0') {
        snprintf(out, cap, "Enter a path and destination first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = fields[0];
    args[1] = fields[1];
    args[2] = NULL;
    (void)what;
    return mate_tool_op(tool_abs, args, NULL, out, cap, ec);
}

static int files_copy(const char *fields[], char *out, size_t cap, int *ec)
{
    return files_two_arg_op("/usr/bin/cp", fields, out, cap, ec, "Copy");
}

static int files_move(const char *fields[], char *out, size_t cap, int *ec)
{
    return files_two_arg_op("/usr/bin/mv", fields, out, cap, ec, "Move");
}

static int files_mkdir(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[2];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a path first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/mkdir", args, NULL, out, cap, ec);
}

static int files_remove(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[2];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a path first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/rm", args, NULL, out, cap, ec);
}

static int files_compress(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[3];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a path first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = "-f";
    args[1] = fields[0];
    args[2] = NULL;
    return mate_tool_op("/usr/bin/compress", args, NULL, out, cap, ec);
}

static int files_tar(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[5];
    if (!fields[0] || fields[0][0] == '\0' ||
        !fields[1] || fields[1][0] == '\0') {
        snprintf(out, cap, "Enter a path and archive name first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    args[0] = "-cf";
    args[1] = fields[1];
    args[2] = fields[0];
    args[3] = NULL;
    return mate_tool_op("/usr/sbin/tar", args, NULL, out, cap, ec);
}

static const struct MateFieldDef files_fields[] = {
    { "Path", "." },
    { "Destination", "" }
};
static const struct MateOpDef files_ops[] = {
    { "List", "list", files_list },
    { "Copy", "copy", files_copy },
    { "Move", "move", files_move },
    { "Make Dir", "mkdir", files_mkdir },
    { "Remove", "remove", files_remove },
    { "Tar", "tar", files_tar },
    { "Compress", "compress", files_compress }
};
static const struct MateApp files_app = {
    "UFiles", "HYBRID",
    "[HYBRID] UFiles - C11 front-end + AT&T System V ls/cp/mv/tar/compress",
    "File manager commands executed by the original AT&T System V tools.",
    "UFiles - HYBRID application\n\n"
    "Front-end: ReUnix C11 GTK 3 window (plain C, no C++).\n"
    "Original tools: AT&T UNIX System V /usr/bin/ls, /usr/bin/cp, /usr/bin/mv,\n"
    "/usr/bin/mkdir, /usr/bin/rm, /usr/sbin/tar and /usr/bin/compress.\n\n"
    "Every file operation is executed by the original AT&T Unix binaries; the\n"
    "window only collects arguments, launches the tool and shows its output.",
    "ls, cp, mv, mkdir, rm, tar, compress",
    (int)(sizeof(files_fields) / sizeof(files_fields[0])), files_fields,
    (int)(sizeof(files_ops) / sizeof(files_ops[0])), files_ops
};

#endif

/* -------------------------------------------------------------- UEditor */

#if defined(MATE_APP_UEDITOR)

static int editor_open(const char *fields[], char *out, size_t cap, int *ec)
{
    const char *args[2];
    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a file first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    if (access(fields[0], R_OK) != 0) {
        snprintf(out, cap, "New file: %s\n[exit 0]\n", fields[0]);
        *ec = 0;
        return 0;
    }
    args[0] = fields[0];
    args[1] = NULL;
    return mate_tool_op("/usr/bin/ed", args, "1,$p\nq\n", out, cap, ec);
}

static int editor_save(const char *fields[], char *out, size_t cap, int *ec)
{
    char clean[1024];
    char script[1400];
    char first[600];
    struct stat st;
    const char *args[2];
    int exists;
    int nonempty;

    if (!fields[0] || fields[0][0] == '\0') {
        snprintf(out, cap, "Enter a file first.\n[exit 1]\n");
        *ec = 1;
        return 0;
    }
    mate_sanitize(fields[1], clean, sizeof(clean));
    exists = (stat(fields[0], &st) == 0);
    nonempty = exists && st.st_size > 0;
    if (nonempty) {
        snprintf(script, sizeof(script), "1,$c\n%s\n.\nw\nq\n", clean);
    } else if (clean[0] != '\0') {
        snprintf(script, sizeof(script), "a\n%s\n.\nw\nq\n", clean);
    } else {
        snprintf(script, sizeof(script), "1,$d\nw\nq\n");
    }
    args[0] = fields[0];
    args[1] = NULL;
    (void)first;
    return mate_tool_op("/usr/bin/ed", args, script, out, cap, ec);
}

static const struct MateFieldDef editor_fields[] = {
    { "File", "/tmp/reunix-edit.txt" },
    { "Text", "" }
};
static const struct MateOpDef editor_ops[] = {
    { "Open File", "open", editor_open },
    { "Save File", "save", editor_save }
};
static const struct MateApp editor_app = {
    "UEditor", "HYBRID",
    "[HYBRID] UEditor - C11 front-end + AT&T System V /usr/bin/ed",
    "Files opened and saved by the original AT&T UNIX System V /usr/bin/ed.",
    "UEditor - HYBRID application\n\n"
    "Front-end: ReUnix C11 GTK 3 window (plain C, no C++).\n"
    "Original tool: AT&T UNIX System V /usr/bin/ed.\n\n"
    "Open sends 1,$p to the real /usr/bin/ed; Save sends ed's change/append and\n"
    "w commands, so the file on disk is written by ed itself.",
    "ed",
    (int)(sizeof(editor_fields) / sizeof(editor_fields[0])), editor_fields,
    (int)(sizeof(editor_ops) / sizeof(editor_ops[0])), editor_ops
};

#endif

/* ----------------------------------------------------------- app lookup */

static const struct MateApp *mate_current_app(void)
{
#if defined(MATE_APP_UNOTE)
    return &note_app;
#elif defined(MATE_APP_UDRIVE)
    return &drive_app;
#elif defined(MATE_APP_UCALCULATOR)
    return &calc_app;
#elif defined(MATE_APP_UTERMINAL)
    return &terminal_app;
#elif defined(MATE_APP_UFILES)
    return &files_app;
#elif defined(MATE_APP_UEDITOR)
    return &editor_app;
#else
#error "compile with one of -DMATE_APP_UNOTE/UDRIVE/UCALCULATOR/UTERMINAL/UFILES/UEDITOR"
#endif
}

static const char *mate_app_icon(void)
{
#if defined(MATE_APP_UNOTE)
    return "accessories-text-editor";
#elif defined(MATE_APP_UDRIVE)
    return "drive-harddisk";
#elif defined(MATE_APP_UCALCULATOR)
    return "accessories-calculator";
#elif defined(MATE_APP_UTERMINAL)
    return "utilities-terminal";
#elif defined(MATE_APP_UFILES)
    return "system-file-manager";
#elif defined(MATE_APP_UEDITOR)
    return "accessories-text-editor";
#endif
}

/* ------------------------------------------------------------------- CLI */

static int mate_cli(const struct MateApp *app, int argc, char *argv[])
{
    const char *fields[MATE_FIELD_MAX];
    const struct MateOpDef *op = NULL;
    char out[MATE_BUF_MAX];
    int i;
    int exit_code = -1;
    int argi;

#if defined(MATE_APP_UTERMINAL)
    if (argc >= 1 && strcmp(argv[0], "spawntest") == 0) {
        char term[1024];
        char shell[1024];
        const char *term_abs;
        if (resident_file("/usr/local/mate/bin/mate-terminal"))
            term_abs = "/usr/local/mate/bin/mate-terminal";
        else
            term_abs = "/usr/X/bin/xterm";
        mate_root_path(term_abs, term, sizeof(term));
        mate_root_path("/bin/sh", shell, sizeof(shell));
        if (access(term, X_OK) != 0) {
            printf("terminal missing: %s\n", term);
            return 1;
        }
        printf("terminal: %s\nshell: %s\n", term_abs, shell);
        return 0;
    }
#endif

    if (argc < 1) {
        fprintf(stderr, "usage: %s --cli <op> [field values...]\n",
                app->name);
        return 2;
    }
    for (i = 0; i < app->nops; i++) {
        if (strcmp(app->ops[i].cli, argv[0]) == 0 ||
            strcmp(app->ops[i].button, argv[0]) == 0) {
            op = &app->ops[i];
            break;
        }
    }
    if (!op) {
        fprintf(stderr, "%s: unknown operation: %s\n", app->name, argv[0]);
        return 2;
    }
    argi = 1;
    for (i = 0; i < app->nfields; i++) {
        if (argi < argc)
            fields[i] = argv[argi++];
        else
            fields[i] = app->fields[i].initial;
    }
    out[0] = '\0';
    op->run(fields, out, sizeof(out), &exit_code);
    fputs(out, stdout);
    return (exit_code == 0) ? 0 : 1;
}

/* ------------------------------------------------------------------ GTK */

#ifdef REUNIX_HAVE_GTK

struct MateUi {
    const struct MateApp *app;
    GtkWidget *entries[MATE_FIELD_MAX];
    GtkWidget *log;
    int op_done;
    int painted_printed;
};

static void mate_ui_log(struct MateUi *ui, const char *text)
{
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(ui->log));
    GtkTextIter end;
    if (!text || !text[0])
        return;
    gtk_text_buffer_get_end_iter(buf, &end);
    gtk_text_buffer_insert(buf, &end, text, -1);
}

static void mate_ui_run_op(struct MateUi *ui, int idx)
{
    const struct MateOpDef *op = &ui->app->ops[idx];
    const char *fields[MATE_FIELD_MAX];
    char out[MATE_BUF_MAX];
    int i;
    int exit_code = -1;

    for (i = 0; i < MATE_FIELD_MAX; i++)
        fields[i] = "";
    for (i = 0; i < ui->app->nfields; i++)
        fields[i] = gtk_entry_get_text(GTK_ENTRY(ui->entries[i]));
    out[0] = '\0';
    op->run(fields, out, sizeof(out), &exit_code);
    mate_ui_log(ui, out);
    ui->op_done = 1;
    gtk_widget_queue_draw(ui->log);
    fputs(out, stdout);
    fflush(stdout);
}

static void on_op_clicked(GtkButton *button, gpointer data)
{
    struct MateUi *ui = (struct MateUi *)data;
    int idx = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(button), "op-index"));
    mate_ui_run_op(ui, idx);
}

static gboolean on_autorun(gpointer data)
{
    struct MateUi *ui = (struct MateUi *)data;
    if (!ui->op_done && ui->app->nops > 0)
        mate_ui_run_op(ui, 0);
    return FALSE;
}

static gboolean on_win_map(GtkWidget *widget, GdkEvent *event, gpointer data)
{
    struct MateUi *ui = (struct MateUi *)data;
    const char *delay = getenv("REUNIX_MATE_AUTORUN_MS");

    (void)widget;
    (void)event;
    gtk_widget_queue_draw(ui->log);
    if (delay && atoi(delay) == 0)
        return FALSE;
    if (delay && atoi(delay) > 0)
        g_timeout_add((guint)atoi(delay), on_autorun, ui);
    else
        g_idle_add(on_autorun, ui);
    return FALSE;
}

static void on_about_clicked(GtkButton *button, gpointer data)
{
    struct MateUi *ui = (struct MateUi *)data;
    (void)button;
    mate_ui_log(ui, "\n");
    mate_ui_log(ui, ui->app->about);
    mate_ui_log(ui, "\n");
}

static gboolean on_win_draw(GtkWidget *widget, cairo_t *cr, gpointer data)
{
    struct MateUi *ui = (struct MateUi *)data;
    (void)widget;
    (void)cr;
    if (ui->op_done && !ui->painted_printed) {
        ui->painted_printed = 1;
        fputs("REUNIX_MATE_HYBRID_WINDOW_PAINTED\n", stdout);
        fflush(stdout);
    }
    return FALSE;
}

static gboolean on_autoclose(gpointer data)
{
    (void)data;
    gtk_main_quit();
    return FALSE;
}

static int mate_ui_run(const struct MateApp *app, const char *arg0)
{
    struct MateUi *ui;
    GtkWidget *win;
    GtkWidget *vbox;
    GtkWidget *label;
    GtkWidget *row;
    GtkWidget *scroller;
    GtkWidget *about_btn;
    int i;
    const char *autoclose;
    char prov[512];

    ui = (struct MateUi *)calloc(1, sizeof(*ui));
    if (!ui)
        return 1;
    ui->app = app;
    win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win), app->title);
    gtk_window_set_icon_name(GTK_WINDOW(win), mate_app_icon());
    gtk_window_set_default_size(GTK_WINDOW(win), 660, 460);
    gtk_window_move(GTK_WINDOW(win), 40, 40);
    g_signal_connect(win, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    vbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(vbox), 12);
    gtk_container_add(GTK_CONTAINER(win), vbox);

    label = gtk_label_new(app->title);
    gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
    gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
    gtk_box_pack_start(GTK_BOX(vbox), label, FALSE, FALSE, 0);

    snprintf(prov, sizeof(prov),
             "[%s] %s - original AT&T UNIX System V tools: %s",
             app->provenance, app->name, app->tools_line);
    label = gtk_label_new(prov);
    gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
    gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
    gtk_box_pack_start(GTK_BOX(vbox), label, FALSE, FALSE, 0);

    for (i = 0; i < app->nfields; i++) {
        row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
        label = gtk_label_new(app->fields[i].label);
        gtk_widget_set_size_request(label, 110, -1);
        gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
        gtk_box_pack_start(GTK_BOX(row), label, FALSE, FALSE, 0);
        ui->entries[i] = gtk_entry_new();
        if (i == 0 && arg0 && arg0[0] != '\0')
            gtk_entry_set_text(GTK_ENTRY(ui->entries[i]), arg0);
        else
            gtk_entry_set_text(GTK_ENTRY(ui->entries[i]),
                               app->fields[i].initial);
        gtk_box_pack_start(GTK_BOX(row), ui->entries[i], TRUE, TRUE, 0);
        gtk_box_pack_start(GTK_BOX(vbox), row, FALSE, FALSE, 0);
    }

    row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    for (i = 0; i < app->nops; i++) {
        GtkWidget *b = gtk_button_new_with_label(app->ops[i].button);
        g_object_set_data(G_OBJECT(b), "op-index", GINT_TO_POINTER(i));
        g_signal_connect(b, "clicked", G_CALLBACK(on_op_clicked), ui);
        gtk_box_pack_start(GTK_BOX(row), b, FALSE, FALSE, 0);
    }
    about_btn = gtk_button_new_with_label("About");
    g_signal_connect(about_btn, "clicked", G_CALLBACK(on_about_clicked), ui);
    gtk_box_pack_end(GTK_BOX(row), about_btn, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(vbox), row, FALSE, FALSE, 0);

    scroller = gtk_scrolled_window_new(NULL, NULL);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroller),
                                   GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    ui->log = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(ui->log), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(ui->log), TRUE);
    gtk_container_add(GTK_CONTAINER(scroller), ui->log);
    gtk_box_pack_start(GTK_BOX(vbox), scroller, TRUE, TRUE, 0);

    gtk_widget_show_all(win);
    g_signal_connect_after(win, "draw", G_CALLBACK(on_win_draw), ui);
    {
        GtkSettings *gs = gtk_settings_get_for_screen(gtk_widget_get_screen(win));
        char *theme_name = NULL;
        char *icon_theme = NULL;
        g_object_get(gs, "gtk-theme-name", &theme_name,
                     "gtk-icon-theme-name", &icon_theme, NULL);
        printf("REUNIX_MATE_HYBRID_THEME=%s\n",
               theme_name ? theme_name : "(unset)");
        printf("REUNIX_MATE_HYBRID_ICON_THEME=%s\n",
               icon_theme ? icon_theme : "(unset)");
        printf("REUNIX_MATE_HYBRID_ICON=%s %s\n", mate_app_icon(),
               gtk_icon_theme_has_icon(gtk_icon_theme_get_default(),
                                       mate_app_icon()) ? "FOUND" : "MISSING");
        fflush(stdout);
        g_free(theme_name);
        g_free(icon_theme);
    }

    g_signal_connect(win, "map-event", G_CALLBACK(on_win_map), ui);
    autoclose = getenv("REUNIX_MATE_AUTOCLOSE_MS");
    if (autoclose && atoi(autoclose) > 0)
        g_timeout_add((guint)atoi(autoclose), on_autoclose, NULL);

    gtk_main();
    return 0;
}

#endif

int main(int argc, char *argv[])
{
    const struct MateApp *app = mate_current_app();

    signal(SIGPIPE, SIG_IGN);
    if (argc >= 2) {
        if (strcmp(argv[1], "--label") == 0) {
            printf("%s\n", app->title);
            return 0;
        }
        if (strcmp(argv[1], "--about") == 0) {
            printf("%s\n", app->about);
            return 0;
        }
        if (strcmp(argv[1], "--tools") == 0) {
            printf("%s\n", app->tools_line);
            return 0;
        }
        if (strcmp(argv[1], "--cli") == 0)
            return mate_cli(app, argc - 2, argv + 2);
        if (strcmp(argv[1], "--help") == 0) {
            printf("usage: %s [--label] [--about] [--tools] [--cli <op> ...]\n",
                   app->name);
            return 0;
        }
    }
#ifdef REUNIX_HAVE_GTK
    gtk_init(&argc, &argv);
#if defined(MATE_APP_UTERMINAL)
    return mate_terminal_run();
#else
    return mate_ui_run(app, argc >= 2 && argv[1][0] != '-' ? argv[1] : NULL);
#endif
#else
    printf("%s\n", app->title);
    printf("usage: %s [--label] [--about] [--tools] [--cli <op> ...]\n",
           app->name);
    return 0;
#endif
}
