/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Clean-room C11 POSIX shell for the ReUnix modern layer.  Runs on the
 * ReUnix Original (Research Unix V7/V10) userland; the preserved historical
 * Bourne shell stays installed as /bin/v7sh.
 *
 * Supported: quoting, parameter expansion ($var, ${...}, ${#var}, #/% strip,
 * :- := :? :+, $(), backticks, $((...))), field splitting, pathname globbing,
 * pipelines (last command status), && ||, if/while/until/for/case, functions,
 * redirects including here-documents and noclobber, and the usual builtins
 * (test, read, printf, echo, cd, pwd, umask, set, unset, export, trap, ...).
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <v7_sys.h>

extern char **environ;

#define SH_NAME "sh"

/* ------------------------------------------------------------------ */
/* small utilities                                                     */
/* ------------------------------------------------------------------ */

static void wr_str(int fd, const char *s)
{
    if (s != NULL && *s != '\0') {
        v7_write(fd, s, strlen(s));
    }
}

static void err_printf(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t len = (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1u;
        v7_write(2, buf, len);
    }
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n == 0 ? 1 : n);
    if (p == NULL) {
        wr_str(2, "sh: out of memory\n");
        v7_exit(2);
    }
    return p;
}

static char *xstrndup(const char *s, size_t n)
{
    char *p = (char *)xmalloc(n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *xstrdup(const char *s)
{
    if (s == NULL) {
        return NULL;
    }
    return xstrndup(s, strlen(s));
}

typedef struct Buf {
    char *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_init(Buf *b)
{
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static void buf_reserve(Buf *b, size_t extra)
{
    size_t need = b->len + extra + 1;
    if (need <= b->cap) {
        return;
    }
    size_t cap = b->cap == 0 ? 64 : b->cap;
    while (cap < need) {
        cap *= 2;
    }
    char *p = (char *)xmalloc(cap);
    if (b->data != NULL) {
        memcpy(p, b->data, b->len);
        free(b->data);
    }
    b->data = p;
    b->cap = cap;
}

static void buf_putc(Buf *b, char c)
{
    buf_reserve(b, 1);
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

static void buf_putn(Buf *b, const char *s, size_t n)
{
    if (n == 0) {
        return;
    }
    buf_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void buf_puts(Buf *b, const char *s)
{
    if (s != NULL) {
        buf_putn(b, s, strlen(s));
    }
}

static char *buf_take(Buf *b)
{
    if (b->data == NULL) {
        return xstrdup("");
    }
    char *p = b->data;
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    return p;
}

static void buf_clear(Buf *b)
{
    b->len = 0;
    if (b->data != NULL) {
        b->data[0] = '\0';
    }
}

typedef struct StrVec {
    char **items;
    int len;
    int cap;
} StrVec;

static void sv_init(StrVec *v)
{
    v->items = NULL;
    v->len = 0;
    v->cap = 0;
}

static void sv_push_take(StrVec *v, char *s)
{
    if (v->len == v->cap) {
        int cap = v->cap == 0 ? 8 : v->cap * 2;
        char **items = (char **)xmalloc((size_t)cap * sizeof(char *));
        if (v->items != NULL) {
            memcpy(items, v->items, (size_t)v->len * sizeof(char *));
            free(v->items);
        }
        v->items = items;
        v->cap = cap;
    }
    v->items[v->len++] = s;
}

static void sv_push(StrVec *v, const char *s)
{
    sv_push_take(v, xstrdup(s == NULL ? "" : s));
}

/* ------------------------------------------------------------------ */
/* variables and functions                                             */
/* ------------------------------------------------------------------ */

typedef struct Var {
    char *name;
    char *value;
    int exported;
    int readonly;
    struct Var *next;
} Var;

static Var *g_vars = NULL;

static Var *var_find(const char *name)
{
    Var *v;
    for (v = g_vars; v != NULL; v = v->next) {
        if (strcmp(v->name, name) == 0) {
            return v;
        }
    }
    return NULL;
}

static const char *var_get(const char *name)
{
    Var *v = var_find(name);
    return v != NULL ? v->value : NULL;
}

static void var_set_keep_export(const char *name, const char *value)
{
    Var *v = var_find(name);
    char *copy = xstrdup(value == NULL ? "" : value);
    if (v != NULL) {
        free(v->value);
        v->value = copy;
        return;
    }
    v = (Var *)xmalloc(sizeof(Var));
    v->name = xstrdup(name);
    v->value = copy;
    v->exported = 0;
    v->readonly = 0;
    v->next = g_vars;
    g_vars = v;
}

static void var_set_exported_flag(const char *name, int exported)
{
    Var *v = var_find(name);
    if (v == NULL) {
        var_set_keep_export(name, "");
        v = var_find(name);
    }
    if (v != NULL) {
        v->exported = exported;
    }
}

static int var_is_readonly(const char *name)
{
    Var *v = var_find(name);
    return v != NULL && v->readonly;
}

static void var_unset(const char *name)
{
    Var **pp = &g_vars;
    while (*pp != NULL) {
        Var *v = *pp;
        if (strcmp(v->name, name) == 0) {
            *pp = v->next;
            free(v->name);
            free(v->value);
            free(v);
            return;
        }
        pp = &v->next;
    }
}

static void import_environment(void)
{
    int i;
    if (environ == NULL) {
        return;
    }
    for (i = 0; environ[i] != NULL; i++) {
        const char *eq = strchr(environ[i], '=');
        if (eq == NULL || eq == environ[i]) {
            continue;
        }
        char *name = xstrndup(environ[i], (size_t)(eq - environ[i]));
        var_set_keep_export(name, eq + 1);
        var_set_exported_flag(name, 1);
        free(name);
    }
}

typedef struct Node Node;
typedef struct Func {
    char *name;
    Node *body;
    struct Func *next;
} Func;

static Func *g_funcs = NULL;

static Func *func_find(const char *name)
{
    Func *f;
    for (f = g_funcs; f != NULL; f = f->next) {
        if (strcmp(f->name, name) == 0) {
            return f;
        }
    }
    return NULL;
}

static void func_define(const char *name, Node *body)
{
    Func *f = func_find(name);
    if (f == NULL) {
        f = (Func *)xmalloc(sizeof(Func));
        f->name = xstrdup(name);
        f->next = g_funcs;
        g_funcs = f;
    }
    f->body = body;
}

static void func_remove(const char *name)
{
    Func **pp = &g_funcs;
    while (*pp != NULL) {
        Func *f = *pp;
        if (strcmp(f->name, name) == 0) {
            *pp = f->next;
            free(f->name);
            free(f);
            return;
        }
        pp = &f->next;
    }
}

/* ------------------------------------------------------------------ */
/* shell state                                                         */
/* ------------------------------------------------------------------ */

static char *shell_name = SH_NAME;
static int last_status = 0;
static int last_bg_pid = 0;
static char **pos_params = NULL;
static int pos_count = 0;
static int opt_errexit = 0;
static int opt_noclobber = 0;
static int opt_nounset = 0;
static int opt_trace = 0;
static int no_errexit = 0;
static int break_count = 0;
static int continue_count = 0;
static int return_flag = 0;
static int return_status = 0;
static int func_depth = 0;
static int exit_trap_running = 0;
static int exit_trap_done = 0;
static char *traps[32];
static int getopts_offset = 0;
static int getopts_last_ind = -1;
static volatile int trap_pending[32];
static int trap_running = 0;
static unsigned int trap_installed_mask = 0;

static void shell_signal_handler(int sig)
{
    int s;
    int self = (int)(size_t)&shell_signal_handler;
    int found = 0;
    (void)sig;
    for (s = 1; s < 32; s++) {
        if ((trap_installed_mask & (1u << s)) == 0)
            continue;
        int old = v7_signal(s, self);
        if (old == 0) {
            trap_pending[s] = 1;
            v7_signal(s, self);
            found = 1;
        }
    }
    if (!found && sig > 0 && sig < 32)
        trap_pending[sig] = 1;
}

/* ------------------------------------------------------------------ */
/* lexer                                                               */
/* ------------------------------------------------------------------ */

enum {
    T_EOF = 0,
    T_NEWLINE,
    T_WORD,
    T_IO_NUMBER,
    T_SEMI,
    T_DSEMI,
    T_AMP,
    T_ANDAND,
    T_OROR,
    T_PIPE,
    T_LPAREN,
    T_RPAREN,
    T_LT,
    T_GT,
    T_DGT,
    T_DLT,
    T_DLT_DASH,
    T_GTAMP,
    T_LTAMP,
    T_GTBAR,
    T_LTGT
};

typedef struct Token {
    int type;
    char *raw;
} Token;

typedef struct Lexer {
    const char *src;
    size_t len;
    size_t pos;
    int incomplete;
} Lexer;

static int is_name_start(int c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static int is_name_char(int c)
{
    return is_name_start(c) || (c >= '0' && c <= '9');
}

static void lex_scan_squote(Lexer *lx)
{
    lx->pos++;
    while (lx->pos < lx->len && lx->src[lx->pos] != '\'') {
        lx->pos++;
    }
    if (lx->pos < lx->len) {
        lx->pos++;
    } else {
        lx->incomplete = 1;
    }
}

static void lex_scan_backtick(Lexer *lx)
{
    lx->pos++;
    while (lx->pos < lx->len && lx->src[lx->pos] != '`') {
        if (lx->src[lx->pos] == '\\' && lx->pos + 1 < lx->len) {
            lx->pos += 2;
        } else {
            lx->pos++;
        }
    }
    if (lx->pos < lx->len) {
        lx->pos++;
    } else {
        lx->incomplete = 1;
    }
}

static void lex_scan_dollar_paren(Lexer *lx)
{
    int depth = 0;

    lx->pos++; /* '$' */
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == '\'') {
            lex_scan_squote(lx);
            continue;
        }
        if (c == '"') {
            lx->pos++;
            while (lx->pos < lx->len && lx->src[lx->pos] != '"') {
                char d = lx->src[lx->pos];
                if (d == '\\' && lx->pos + 1 < lx->len) {
                    lx->pos += 2;
                } else if (d == '`') {
                    lex_scan_backtick(lx);
                } else if (d == '$' && lx->pos + 1 < lx->len &&
                           lx->src[lx->pos + 1] == '(') {
                    lex_scan_dollar_paren(lx);
                } else if (d == '$' && lx->pos + 1 < lx->len &&
                           lx->src[lx->pos + 1] == '{') {
                    /* handled below through normal scan of brace */
                    lx->pos += 2;
                } else {
                    lx->pos++;
                }
            }
            if (lx->pos < lx->len) {
                lx->pos++;
            } else {
                lx->incomplete = 1;
                return;
            }
            continue;
        }
        if (c == '`') {
            lex_scan_backtick(lx);
            continue;
        }
        if (c == '(') {
            depth++;
            lx->pos++;
            continue;
        }
        if (c == ')') {
            depth--;
            lx->pos++;
            if (depth == 0) {
                return;
            }
            if (depth < 0) {
                return;
            }
            continue;
        }
        lx->pos++;
    }
    lx->incomplete = 1;
}

static void lex_scan_brace(Lexer *lx)
{
    int depth = 1;

    lx->pos += 2; /* "${" */
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == '\'') {
            lex_scan_squote(lx);
            continue;
        }
        if (c == '"') {
            lx->pos++;
            while (lx->pos < lx->len && lx->src[lx->pos] != '"') {
                if (lx->src[lx->pos] == '\\' && lx->pos + 1 < lx->len) {
                    lx->pos += 2;
                } else if (lx->src[lx->pos] == '`') {
                    lex_scan_backtick(lx);
                } else {
                    lx->pos++;
                }
            }
            if (lx->pos < lx->len) {
                lx->pos++;
            } else {
                lx->incomplete = 1;
                return;
            }
            continue;
        }
        if (c == '`') {
            lex_scan_backtick(lx);
            continue;
        }
        if (c == '$' && lx->pos + 1 < lx->len && lx->src[lx->pos + 1] == '{') {
            depth++;
            lx->pos += 2;
            continue;
        }
        if (c == '}') {
            depth--;
            lx->pos++;
            if (depth == 0) {
                return;
            }
            continue;
        }
        lx->pos++;
    }
    lx->incomplete = 1;
}

static void lex_scan_dquote(Lexer *lx)
{
    lx->pos++;
    while (lx->pos < lx->len && lx->src[lx->pos] != '"') {
        char c = lx->src[lx->pos];
        if (c == '\\' && lx->pos + 1 < lx->len) {
            lx->pos += 2;
        } else if (c == '`') {
            lex_scan_backtick(lx);
        } else if (c == '$' && lx->pos + 1 < lx->len &&
                   lx->src[lx->pos + 1] == '(') {
            lex_scan_dollar_paren(lx);
        } else if (c == '$' && lx->pos + 1 < lx->len &&
                   lx->src[lx->pos + 1] == '{') {
            lex_scan_brace(lx);
        } else {
            lx->pos++;
        }
    }
    if (lx->pos < lx->len) {
        lx->pos++;
    } else {
        lx->incomplete = 1;
    }
}

static void lex_scan_word(Lexer *lx, Token *tok)
{
    size_t start = lx->pos;

    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ';' ||
            c == '&' || c == '|' || c == '(' || c == ')' || c == '<' ||
            c == '>') {
            break;
        }
        if (c == '\\') {
            if (lx->pos + 1 < lx->len) {
                lx->pos += 2;
            } else {
                lx->pos++;
                lx->incomplete = 1;
            }
            continue;
        }
        if (c == '\'') {
            int before = lx->incomplete;
            lex_scan_squote(lx);
            if (lx->incomplete != before) {
                break;
            }
            continue;
        }
        if (c == '"') {
            int before = lx->incomplete;
            lex_scan_dquote(lx);
            if (lx->incomplete != before) {
                break;
            }
            continue;
        }
        if (c == '`') {
            int before = lx->incomplete;
            lex_scan_backtick(lx);
            if (lx->incomplete != before) {
                break;
            }
            continue;
        }
        if (c == '$' && lx->pos + 1 < lx->len) {
            if (lx->src[lx->pos + 1] == '(') {
                int before = lx->incomplete;
                lex_scan_dollar_paren(lx);
                if (lx->incomplete != before) {
                    break;
                }
                continue;
            }
            if (lx->src[lx->pos + 1] == '{') {
                int before = lx->incomplete;
                lex_scan_brace(lx);
                if (lx->incomplete != before) {
                    break;
                }
                continue;
            }
        }
        lx->pos++;
    }
    tok->type = T_WORD;
    tok->raw = xstrndup(lx->src + start, lx->pos - start);
}

static void lex_skip_space(Lexer *lx)
{
    for (;;) {
        if (lx->pos >= lx->len) {
            return;
        }
        char c = lx->src[lx->pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            lx->pos++;
            continue;
        }
        if (c == '\\' && lx->pos + 1 < lx->len && lx->src[lx->pos + 1] == '\n') {
            lx->pos += 2;
            continue;
        }
        if (c == '#') {
            while (lx->pos < lx->len && lx->src[lx->pos] != '\n') {
                lx->pos++;
            }
            continue;
        }
        return;
    }
}

static Token lex_next(Lexer *lx)
{
    Token t;
    char c;

    t.type = T_EOF;
    t.raw = NULL;
    lex_skip_space(lx);
    if (lx->pos >= lx->len) {
        return t;
    }
    c = lx->src[lx->pos];

    if (c == '\n') {
        lx->pos++;
        t.type = T_NEWLINE;
        return t;
    }
    if (c == ';') {
        lx->pos++;
        if (lx->pos < lx->len && lx->src[lx->pos] == ';') {
            lx->pos++;
            t.type = T_DSEMI;
        } else {
            t.type = T_SEMI;
        }
        return t;
    }
    if (c == '&') {
        lx->pos++;
        if (lx->pos < lx->len && lx->src[lx->pos] == '&') {
            lx->pos++;
            t.type = T_ANDAND;
        } else {
            t.type = T_AMP;
        }
        return t;
    }
    if (c == '|') {
        lx->pos++;
        if (lx->pos < lx->len && lx->src[lx->pos] == '|') {
            lx->pos++;
            t.type = T_OROR;
        } else {
            t.type = T_PIPE;
        }
        return t;
    }
    if (c == '(') {
        lx->pos++;
        t.type = T_LPAREN;
        return t;
    }
    if (c == ')') {
        lx->pos++;
        t.type = T_RPAREN;
        return t;
    }
    if (c == '<') {
        lx->pos++;
        if (lx->pos < lx->len && lx->src[lx->pos] == '<') {
            lx->pos++;
            if (lx->pos < lx->len && lx->src[lx->pos] == '-') {
                lx->pos++;
                t.type = T_DLT_DASH;
            } else {
                t.type = T_DLT;
            }
        } else if (lx->pos < lx->len && lx->src[lx->pos] == '&') {
            lx->pos++;
            t.type = T_LTAMP;
        } else if (lx->pos < lx->len && lx->src[lx->pos] == '>') {
            lx->pos++;
            t.type = T_LTGT;
        } else {
            t.type = T_LT;
        }
        return t;
    }
    if (c == '>') {
        lx->pos++;
        if (lx->pos < lx->len && lx->src[lx->pos] == '>') {
            lx->pos++;
            t.type = T_DGT;
        } else if (lx->pos < lx->len && lx->src[lx->pos] == '&') {
            lx->pos++;
            t.type = T_GTAMP;
        } else if (lx->pos < lx->len && lx->src[lx->pos] == '|') {
            lx->pos++;
            t.type = T_GTBAR;
        } else {
            t.type = T_GT;
        }
        return t;
    }
    if (c >= '0' && c <= '9') {
        size_t p = lx->pos;
        while (p < lx->len && lx->src[p] >= '0' && lx->src[p] <= '9') {
            p++;
        }
        if (p < lx->len && (lx->src[p] == '<' || lx->src[p] == '>')) {
            t.raw = xstrndup(lx->src + lx->pos, p - lx->pos);
            lx->pos = p;
            t.type = T_IO_NUMBER;
            return t;
        }
    }
    lex_scan_word(lx, &t);
    return t;
}

/* ------------------------------------------------------------------ */
/* AST                                                                 */
/* ------------------------------------------------------------------ */

enum {
    NK_SIMPLE = 1,
    NK_LIST,
    NK_AND,
    NK_OR,
    NK_PIPE,
    NK_IF,
    NK_WHILE,
    NK_FOR,
    NK_CASE,
    NK_GROUP,
    NK_SUBSHELL,
    NK_FUNC
};

typedef struct Redir {
    int type;
    int fd;
    char *word;
    int hd_quoted;
    int hd_strip;
    char *hd_body;
    size_t hd_len;
    struct Redir *next;
} Redir;

typedef struct SimpleCmd {
    char **words;
    int nwords;
    Redir *redirs;
} SimpleCmd;

typedef struct CaseItem {
    char **patterns;
    int npatterns;
    struct CaseItem *next;
    Node *body;
} CaseItem;

typedef struct ListItem {
    Node *node;
    int async;
    struct ListItem *next;
} ListItem;

struct Node {
    int kind;
    SimpleCmd *simple;
    ListItem *list;
    Node *left;
    Node *right;
    Node **stages;
    int nstages;
    int negate;
    Node *cond;
    Node *then_body;
    Node *else_body;
    int is_until;
    char *for_var;
    char **for_words;
    int nfor_words;
    int for_has_in;
    Node *for_body;
    char *case_word;
    CaseItem *cases;
    Node *body;
    char *func_name;
};

/* ------------------------------------------------------------------ */
/* parser                                                              */
/* ------------------------------------------------------------------ */

typedef struct PendingHere {
    Redir *redir;
    struct PendingHere *next;
} PendingHere;

typedef struct Parser {
    Lexer lx;
    Token tok;
    int have_tok;
    int error;
    int incomplete;
    PendingHere *pending_head;
    PendingHere *pending_tail;
} Parser;

static void parser_error(Parser *p, const char *msg)
{
    if (p->error) {
        return;
    }
    p->error = 1;
    if (p->tok.type == T_EOF) {
        p->incomplete = 1;
    }
    if (!p->incomplete) {
        err_printf("sh: syntax error: %s\n", msg);
    }
}

static Token parser_peek(Parser *p)
{
    if (!p->have_tok) {
        p->tok = lex_next(&p->lx);
        if (p->lx.incomplete) {
            /* keep the token; EOF forces incomplete classification */
        }
        p->have_tok = 1;
    }
    return p->tok;
}

static void parser_free_token(Token *t)
{
    if (t->raw != NULL) {
        free(t->raw);
        t->raw = NULL;
    }
}

static void parser_drain_heredocs(Parser *p);

static void parser_consume(Parser *p)
{
    int was_newline = (p->tok.type == T_NEWLINE);
    parser_free_token(&p->tok);
    p->have_tok = 0;
    if (was_newline) {
        parser_drain_heredocs(p);
    }
}

static int tok_is_word(Token t, const char *word)
{
    return t.type == T_WORD && t.raw != NULL && strcmp(t.raw, word) == 0;
}

static int at_terminator(Parser *p, int stop_tok, const char *const *stop_words,
                         int nstop_words)
{
    Token t = parser_peek(p);
    int i;

    if (t.type == T_EOF) {
        return 1;
    }
    if (stop_tok != 0 && t.type == stop_tok) {
        return 1;
    }
    if (t.type == T_WORD) {
        for (i = 0; i < nstop_words; i++) {
            if (strcmp(t.raw, stop_words[i]) == 0) {
                return 1;
            }
        }
    }
    return 0;
}

static void parser_drain_heredocs(Parser *p)
{
    while (p->pending_head != NULL) {
        PendingHere *ph = p->pending_head;
        Redir *r = ph->redir;
        Buf body;
        int found = 0;

        p->pending_head = ph->next;
        if (p->pending_head == NULL) {
            p->pending_tail = NULL;
        }
        free(ph);

        buf_init(&body);
        while (p->lx.pos < p->lx.len) {
            size_t line_start = p->lx.pos;
            size_t content_start;
            size_t content_end;
            size_t line_end;
            size_t i;

            while (p->lx.pos < p->lx.len && p->lx.src[p->lx.pos] != '\n') {
                p->lx.pos++;
            }
            line_end = p->lx.pos;
            content_start = line_start;
            content_end = line_end;
            if (r->hd_strip) {
                while (content_start < content_end &&
                       p->lx.src[content_start] == '\t') {
                    content_start++;
                }
            }
            {
                size_t dlen = content_end - content_start;
                size_t elen = strlen(r->word);
                if (dlen == elen && memcmp(p->lx.src + content_start, r->word, elen) == 0) {
                    found = 1;
                    if (p->lx.pos < p->lx.len) {
                        p->lx.pos++;
                    }
                    break;
                }
            }
            for (i = content_start; i < content_end; i++) {
                buf_putc(&body, p->lx.src[i]);
            }
            if (p->lx.pos < p->lx.len) {
                buf_putc(&body, '\n');
                p->lx.pos++;
            }
        }
        if (!found) {
            p->incomplete = 1;
            p->error = 1;
            free(body.data);
            continue;
        }
        r->hd_body = body.data != NULL ? body.data : xstrdup("");
        r->hd_len = body.len;
    }
}

static Node *new_node(int kind)
{
    Node *n = (Node *)xmalloc(sizeof(Node));
    memset(n, 0, sizeof(Node));
    n->kind = kind;
    return n;
}

static Node *parse_list(Parser *p, int stop_tok, const char *const *stop_words,
                        int nstop_words);
static Node *parse_command(Parser *p);
static Node *parse_and_or(Parser *p);

static void parser_skip_newlines(Parser *p)
{
    while (parser_peek(p).type == T_NEWLINE) {
        parser_consume(p);
    }
}

static int word_is_assignment(const char *raw)
{
    size_t i = 0;
    if (raw == NULL || !is_name_start((unsigned char)raw[0])) {
        return 0;
    }
    while (raw[i] != '\0' && raw[i] != '=') {
        if (!is_name_char((unsigned char)raw[i])) {
            return 0;
        }
        i++;
    }
    return raw[i] == '=';
}

static int raw_has_quotes(const char *s)
{
    for (; *s != '\0'; s++) {
        if (*s == '\'' || *s == '"' || *s == '\\') {
            return 1;
        }
    }
    return 0;
}

static char *unquote_delimiter(const char *raw)
{
    Buf b;
    size_t i = 0;
    buf_init(&b);
    while (raw[i] != '\0') {
        char c = raw[i];
        if (c == '\'') {
            i++;
            while (raw[i] != '\0' && raw[i] != '\'') {
                buf_putc(&b, raw[i++]);
            }
            if (raw[i] == '\'') {
                i++;
            }
        } else if (c == '"') {
            i++;
            while (raw[i] != '\0' && raw[i] != '"') {
                if (raw[i] == '\\' && raw[i + 1] != '\0') {
                    char nx = raw[i + 1];
                    if (nx == '$' || nx == '`' || nx == '"' || nx == '\\' || nx == '\n') {
                        i++;
                        buf_putc(&b, raw[i++]);
                        continue;
                    }
                }
                buf_putc(&b, raw[i++]);
            }
            if (raw[i] == '"') {
                i++;
            }
        } else if (c == '\\' && raw[i + 1] != '\0') {
            i++;
            buf_putc(&b, raw[i++]);
        } else {
            buf_putc(&b, raw[i++]);
        }
    }
    return buf_take(&b);
}

static void pending_add(Parser *p, Redir *r)
{
    PendingHere *ph = (PendingHere *)xmalloc(sizeof(PendingHere));
    ph->redir = r;
    ph->next = NULL;
    if (p->pending_tail != NULL) {
        p->pending_tail->next = ph;
    } else {
        p->pending_head = ph;
    }
    p->pending_tail = ph;
}

static Redir *parse_redir(Parser *p)
{
    Redir *r = (Redir *)xmalloc(sizeof(Redir));
    Token t;
    int fd = -1;

    memset(r, 0, sizeof(Redir));
    t = parser_peek(p);
    if (t.type == T_IO_NUMBER) {
        fd = atoi(t.raw);
        parser_consume(p);
        t = parser_peek(p);
    }
    r->type = t.type;
    r->fd = fd;
    parser_consume(p);

    if (r->type == T_DLT || r->type == T_DLT_DASH) {
        Token d;
        if (parser_peek(p).type != T_WORD) {
            parser_error(p, "missing here-document delimiter");
            free(r);
            return NULL;
        }
        d = parser_peek(p);
        r->word = unquote_delimiter(d.raw);
        r->hd_quoted = raw_has_quotes(d.raw);
        r->hd_strip = (r->type == T_DLT_DASH);
        parser_consume(p);
        pending_add(p, r);
        return r;
    }
    if (parser_peek(p).type != T_WORD) {
        parser_error(p, "missing redirection target");
        free(r);
        return NULL;
    }
    r->word = xstrdup(parser_peek(p).raw);
    parser_consume(p);
    return r;
}

static void sc_add_word(SimpleCmd *sc, const char *raw)
{
    char **nw = (char **)xmalloc((size_t)(sc->nwords + 1) * sizeof(char *));
    if (sc->nwords > 0) {
        memcpy(nw, sc->words, (size_t)sc->nwords * sizeof(char *));
    }
    nw[sc->nwords++] = xstrdup(raw);
    free(sc->words);
    sc->words = nw;
}

static Node *parse_simple(Parser *p, char *first_word)
{
    SimpleCmd *sc = (SimpleCmd *)xmalloc(sizeof(SimpleCmd));
    Redir **tail = &sc->redirs;

    sc->words = NULL;
    sc->nwords = 0;
    sc->redirs = NULL;
    if (first_word != NULL) {
        sc_add_word(sc, first_word);
        free(first_word);
    }
    for (;;) {
        Token t = parser_peek(p);
        if (t.type == T_WORD) {
            sc_add_word(sc, t.raw);
            parser_consume(p);
        } else if (t.type == T_IO_NUMBER || t.type == T_LT || t.type == T_GT ||
                   t.type == T_DGT || t.type == T_DLT || t.type == T_DLT_DASH ||
                   t.type == T_GTAMP || t.type == T_LTAMP || t.type == T_GTBAR ||
                   t.type == T_LTGT) {
            Redir *r = parse_redir(p);
            if (r == NULL) {
                return NULL;
            }
            *tail = r;
            tail = &r->next;
        } else {
            break;
        }
    }
    if (sc->nwords == 0 && sc->redirs == NULL) {
        parser_error(p, "unexpected token");
        return NULL;
    }
    {
        Node *n = new_node(NK_SIMPLE);
        n->simple = sc;
        return n;
    }
}

static Node *parse_if_tail(Parser *p)
{
    static const char *const stop_then[] = {"then"};
    static const char *const stop_elif[] = {"elif", "else", "fi"};
    Node *n;
    Node *cond;
    Node *then_body;
    Node *else_body = NULL;

    cond = parse_list(p, 0, stop_then, 1);
    if (p->error) {
        return NULL;
    }
    if (!tok_is_word(parser_peek(p), "then")) {
        parser_error(p, "expected then");
        return NULL;
    }
    parser_consume(p);
    then_body = parse_list(p, 0, stop_elif, 3);
    if (p->error) {
        return NULL;
    }
    if (tok_is_word(parser_peek(p), "elif")) {
        parser_consume(p);
        else_body = parse_if_tail(p);
        if (else_body == NULL) {
            return NULL;
        }
    } else if (tok_is_word(parser_peek(p), "else")) {
        static const char *const stop_fi[] = {"fi"};
        parser_consume(p);
        else_body = parse_list(p, 0, stop_fi, 1);
        if (p->error) {
            return NULL;
        }
    }
    if (!tok_is_word(parser_peek(p), "fi")) {
        parser_error(p, "expected fi");
        return NULL;
    }
    parser_consume(p);
    n = new_node(NK_IF);
    n->cond = cond;
    n->then_body = then_body;
    n->else_body = else_body;
    return n;
}

static Node *parse_command(Parser *p)
{
    Token t = parser_peek(p);

    if (t.type == T_LPAREN) {
        static const char *const none[] = {""};
        Node *n;
        Node *body;
        parser_consume(p);
        body = parse_list(p, T_RPAREN, none, 0);
        if (p->error) {
            return NULL;
        }
        if (parser_peek(p).type != T_RPAREN) {
            parser_error(p, "expected )");
            return NULL;
        }
        parser_consume(p);
        n = new_node(NK_SUBSHELL);
        n->body = body;
        return n;
    }
    if (t.type == T_WORD && t.raw != NULL) {
        if (strcmp(t.raw, "if") == 0) {
            parser_consume(p);
            return parse_if_tail(p);
        }
        if (strcmp(t.raw, "while") == 0 || strcmp(t.raw, "until") == 0) {
            static const char *const stop_do[] = {"do"};
            static const char *const stop_done[] = {"done"};
            int is_until = (t.raw[0] == 'u');
            Node *n;
            Node *cond;
            Node *body;
            parser_consume(p);
            cond = parse_list(p, 0, stop_do, 1);
            if (p->error) {
                return NULL;
            }
            if (!tok_is_word(parser_peek(p), "do")) {
                parser_error(p, "expected do");
                return NULL;
            }
            parser_consume(p);
            body = parse_list(p, 0, stop_done, 1);
            if (p->error) {
                return NULL;
            }
            if (!tok_is_word(parser_peek(p), "done")) {
                parser_error(p, "expected done");
                return NULL;
            }
            parser_consume(p);
            n = new_node(NK_WHILE);
            n->cond = cond;
            n->body = body;
            n->is_until = is_until;
            return n;
        }
        if (strcmp(t.raw, "for") == 0) {
            static const char *const stop_done[] = {"done"};
            Node *n;
            char *var;
            char **words = NULL;
            int nwords = 0;
            int has_in = 0;
            Node *body;
            parser_consume(p);
            if (parser_peek(p).type != T_WORD) {
                parser_error(p, "expected for variable");
                return NULL;
            }
            var = xstrdup(parser_peek(p).raw);
            parser_consume(p);
            parser_skip_newlines(p);
            if (tok_is_word(parser_peek(p), "in")) {
                has_in = 1;
                parser_consume(p);
                for (;;) {
                    Token wt = parser_peek(p);
                    if (wt.type == T_WORD) {
                        char **nw = (char **)xmalloc((size_t)(nwords + 1) * sizeof(char *));
                        if (nwords > 0) {
                            memcpy(nw, words, (size_t)nwords * sizeof(char *));
                        }
                        nw[nwords++] = xstrdup(wt.raw);
                        free(words);
                        words = nw;
                        parser_consume(p);
                    } else {
                        break;
                    }
                }
            }
            if (parser_peek(p).type == T_SEMI) {
                parser_consume(p);
            } else if (parser_peek(p).type == T_NEWLINE) {
                parser_consume(p);
            }
            parser_skip_newlines(p);
            if (!tok_is_word(parser_peek(p), "do")) {
                parser_error(p, "expected do");
                return NULL;
            }
            parser_consume(p);
            body = parse_list(p, 0, stop_done, 1);
            if (p->error) {
                return NULL;
            }
            if (!tok_is_word(parser_peek(p), "done")) {
                parser_error(p, "expected done");
                return NULL;
            }
            parser_consume(p);
            n = new_node(NK_FOR);
            n->for_var = var;
            n->for_words = words;
            n->nfor_words = nwords;
            n->for_has_in = has_in;
            n->for_body = body;
            return n;
        }
        if (strcmp(t.raw, "case") == 0) {
            Node *n;
            char *word;
            CaseItem *head = NULL;
            CaseItem **tail = &head;
            static const char *const stop_esac[] = {"esac"};
            parser_consume(p);
            if (parser_peek(p).type != T_WORD) {
                parser_error(p, "expected case word");
                return NULL;
            }
            word = xstrdup(parser_peek(p).raw);
            parser_consume(p);
            parser_skip_newlines(p);
            if (!tok_is_word(parser_peek(p), "in")) {
                parser_error(p, "expected in");
                return NULL;
            }
            parser_consume(p);
            parser_skip_newlines(p);
            while (!p->error && !tok_is_word(parser_peek(p), "esac") &&
                   parser_peek(p).type != T_EOF) {
                CaseItem *ci = (CaseItem *)xmalloc(sizeof(CaseItem));
                char **pats = NULL;
                int npats = 0;
                memset(ci, 0, sizeof(CaseItem));
                if (parser_peek(p).type == T_LPAREN) {
                    parser_consume(p);
                }
                for (;;) {
                    if (parser_peek(p).type != T_WORD) {
                        parser_error(p, "expected case pattern");
                        break;
                    }
                    {
                        char **np = (char **)xmalloc((size_t)(npats + 1) * sizeof(char *));
                        if (npats > 0) {
                            memcpy(np, pats, (size_t)npats * sizeof(char *));
                        }
                        np[npats++] = xstrdup(parser_peek(p).raw);
                        free(pats);
                        pats = np;
                    }
                    parser_consume(p);
                    if (parser_peek(p).type == T_PIPE) {
                        parser_consume(p);
                        continue;
                    }
                    break;
                }
                if (p->error) {
                    return NULL;
                }
                if (parser_peek(p).type != T_RPAREN) {
                    parser_error(p, "expected ) in case");
                    return NULL;
                }
                parser_consume(p);
                ci->patterns = pats;
                ci->npatterns = npats;
                ci->body = parse_list(p, T_DSEMI, stop_esac, 1);
                if (p->error) {
                    return NULL;
                }
                if (parser_peek(p).type == T_DSEMI) {
                    parser_consume(p);
                    parser_skip_newlines(p);
                }
                *tail = ci;
                tail = &ci->next;
            }
            if (!tok_is_word(parser_peek(p), "esac")) {
                parser_error(p, "expected esac");
                return NULL;
            }
            parser_consume(p);
            n = new_node(NK_CASE);
            n->case_word = word;
            n->cases = head;
            return n;
        }
        if (strcmp(t.raw, "{") == 0) {
            static const char *const stop_brace[] = {"}"};
            Node *n;
            Node *body;
            parser_consume(p);
            body = parse_list(p, 0, stop_brace, 1);
            if (p->error) {
                return NULL;
            }
            if (!tok_is_word(parser_peek(p), "}")) {
                parser_error(p, "expected }");
                return NULL;
            }
            parser_consume(p);
            n = new_node(NK_GROUP);
            n->body = body;
            return n;
        }
        if (strcmp(t.raw, "!") == 0) {
            /* handled in parse_pipeline, not here */
        }
        /* simple command or function definition */
        {
            char *first = xstrdup(t.raw);
            parser_consume(p);
            if (parser_peek(p).type == T_LPAREN) {
                parser_consume(p);
                if (parser_peek(p).type != T_RPAREN) {
                    parser_error(p, "expected ) in function definition");
                    free(first);
                    return NULL;
                }
                parser_consume(p);
                {
                    Node *body = parse_command(p);
                    if (body == NULL) {
                        free(first);
                        return NULL;
                    }
                    {
                        Node *n = new_node(NK_FUNC);
                        n->func_name = first;
                        n->body = body;
                        return n;
                    }
                }
            }
            return parse_simple(p, first);
        }
    }
    if (t.type == T_IO_NUMBER || t.type == T_LT || t.type == T_GT ||
        t.type == T_DGT || t.type == T_DLT || t.type == T_DLT_DASH ||
        t.type == T_GTAMP || t.type == T_LTAMP || t.type == T_GTBAR ||
        t.type == T_LTGT) {
        return parse_simple(p, NULL);
    }
    parser_error(p, "unexpected token");
    return NULL;
}

static Node *parse_pipeline(Parser *p)
{
    int negate = 0;
    Node *first;
    Node **stages = NULL;
    int nstages = 0;

    if (tok_is_word(parser_peek(p), "!")) {
        negate = 1;
        parser_consume(p);
    }
    first = parse_command(p);
    if (first == NULL) {
        return NULL;
    }
    if (parser_peek(p).type == T_PIPE) {
        stages = (Node **)xmalloc(sizeof(Node *));
        stages[0] = first;
        nstages = 1;
        while (parser_peek(p).type == T_PIPE) {
            Node *nextc;
            parser_consume(p);
            parser_skip_newlines(p);
            nextc = parse_command(p);
            if (nextc == NULL) {
                return NULL;
            }
            {
                Node **ns = (Node **)xmalloc((size_t)(nstages + 1) * sizeof(Node *));
                memcpy(ns, stages, (size_t)nstages * sizeof(Node *));
                ns[nstages++] = nextc;
                free(stages);
                stages = ns;
            }
        }
        {
            Node *n = new_node(NK_PIPE);
            n->stages = stages;
            n->nstages = nstages;
            n->negate = negate;
            return n;
        }
    }
    if (negate) {
        Node *n = new_node(NK_PIPE);
        n->stages = (Node **)xmalloc(sizeof(Node *));
        n->stages[0] = first;
        n->nstages = 1;
        n->negate = 1;
        return n;
    }
    return first;
}

static Node *parse_and_or(Parser *p)
{
    Node *left = parse_pipeline(p);
    if (left == NULL) {
        return NULL;
    }
    while (parser_peek(p).type == T_ANDAND || parser_peek(p).type == T_OROR) {
        int is_or = (parser_peek(p).type == T_OROR);
        Node *right;
        Node *n;
        parser_consume(p);
        parser_skip_newlines(p);
        right = parse_pipeline(p);
        if (right == NULL) {
            return NULL;
        }
        n = new_node(is_or ? NK_OR : NK_AND);
        n->left = left;
        n->right = right;
        left = n;
    }
    return left;
}

static Node *parse_list(Parser *p, int stop_tok, const char *const *stop_words,
                        int nstop_words)
{
    ListItem *head = NULL;
    ListItem **tail = &head;
    Node *list_node;

    parser_skip_newlines(p);
    while (!at_terminator(p, stop_tok, stop_words, nstop_words) && !p->error) {
        Node *item = parse_and_or(p);
        int async = 0;
        ListItem *li;
        if (p->error || item == NULL) {
            break;
        }
        if (parser_peek(p).type == T_AMP) {
            async = 1;
            parser_consume(p);
        } else if (parser_peek(p).type == T_SEMI) {
            parser_consume(p);
        } else if (parser_peek(p).type == T_NEWLINE) {
            parser_consume(p);
        }
        li = (ListItem *)xmalloc(sizeof(ListItem));
        li->node = item;
        li->async = async;
        li->next = NULL;
        *tail = li;
        tail = &li->next;
        parser_skip_newlines(p);
        if (parser_peek(p).type != T_EOF &&
            !at_terminator(p, stop_tok, stop_words, nstop_words)) {
            /* A new command may follow only after a separator.  If the
               previous command stopped without one, parse_and_or already
               consumed everything legal. */
            if (parser_peek(p).type == T_WORD ||
                parser_peek(p).type == T_IO_NUMBER ||
                parser_peek(p).type == T_LPAREN) {
                /* missing separator: keep parsing only when the previous
                   item had a separator; otherwise flag it. */
            }
        }
    }
    list_node = new_node(NK_LIST);
    list_node->list = head;
    return list_node;
}

static Node *parse_program(Parser *p)
{
    Node *n = parse_list(p, 0, NULL, 0);
    if (p->error) {
        return NULL;
    }
    if (p->lx.incomplete) {
        p->error = 1;
        p->incomplete = 1;
        return NULL;
    }
    if (parser_peek(p).type != T_EOF) {
        parser_error(p, "unexpected trailing token");
        return NULL;
    }
    return n;
}

/* forward declarations for evaluation */
static int exec_node(Node *n, int ignore_e);
static int eval_in_current(const char *text, size_t len);
static void shell_exit(int status);
static void run_pending_traps(void);
static int eval_text(const char *text, size_t len);
static char *expand_to_string(const char *raw);

/* ------------------------------------------------------------------ */
/* expansion                                                           */
/* ------------------------------------------------------------------ */

typedef struct QStr {
    char *s;
    unsigned char *q;
    size_t len;
    size_t cap;
} QStr;

static void qs_init(QStr *q)
{
    q->s = NULL;
    q->q = NULL;
    q->len = 0;
    q->cap = 0;
}

static void qs_reserve(QStr *q, size_t extra)
{
    size_t need = q->len + extra + 1;
    if (need <= q->cap) {
        return;
    }
    size_t cap = q->cap == 0 ? 64 : q->cap;
    while (cap < need) {
        cap *= 2;
    }
    char *ns = (char *)xmalloc(cap);
    unsigned char *nq = (unsigned char *)xmalloc(cap);
    if (q->s != NULL) {
        memcpy(ns, q->s, q->len);
        memcpy(nq, q->q, q->len);
        free(q->s);
        free(q->q);
    }
    q->s = ns;
    q->q = nq;
    q->cap = cap;
}

static void qs_mark(QStr *q)
{
    qs_reserve(q, 1);
    q->s[q->len] = '\0';
    q->q[q->len] = 2;
    q->len++;
}

static void qs_put(QStr *q, char c, unsigned char flag)
{
    qs_reserve(q, 1);
    q->s[q->len] = c;
    q->q[q->len] = flag;
    q->len++;
}

static char *qs_plain(QStr *q)
{
    Buf b;
    size_t i;
    buf_init(&b);
    for (i = 0; i < q->len; i++) {
        if (q->q[i] == 2) {
            continue;
        }
        buf_putc(&b, q->s[i]);
    }
    return buf_take(&b);
}

static char *num_str(long v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%ld", v);
    return xstrdup(buf);
}

static char *param_value_special(const char *name, int *is_set, int *is_null)
{
    char *val = NULL;
    *is_set = 1;
    *is_null = 0;
    if (strcmp(name, "?") == 0) {
        val = num_str(last_status);
    } else if (strcmp(name, "#") == 0) {
        val = num_str(pos_count);
    } else if (strcmp(name, "$") == 0) {
        val = num_str(v7_getpid());
    } else if (strcmp(name, "!") == 0) {
        if (last_bg_pid > 0) {
            val = num_str(last_bg_pid);
        } else {
            val = xstrdup("");
        }
    } else if (strcmp(name, "0") == 0) {
        val = xstrdup(shell_name != NULL ? shell_name : "sh");
    } else if (strcmp(name, "@") == 0 || strcmp(name, "*") == 0) {
        Buf b;
        int i;
        char sep = ' ';
        if (strcmp(name, "*") == 0) {
            const char *ifs = var_get("IFS");
            if (ifs != NULL)
                sep = ifs[0] != '\0' ? ifs[0] : ' ';
        }
        buf_init(&b);
        for (i = 0; i < pos_count; i++) {
            if (i > 0) {
                buf_putc(&b, sep);
            }
            buf_puts(&b, pos_params[i]);
        }
        val = buf_take(&b);
    } else if (strcmp(name, "-") == 0) {
        Buf b;
        buf_init(&b);
        if (opt_errexit) buf_putc(&b, 'e');
        if (opt_noclobber) buf_putc(&b, 'C');
        if (opt_nounset) buf_putc(&b, 'u');
        if (opt_trace) buf_putc(&b, 'x');
        val = buf_take(&b);
    } else if (name[0] >= '0' && name[0] <= '9') {
        int idx = atoi(name);
        if (idx == 0) {
            val = xstrdup(shell_name != NULL ? shell_name : "sh");
        } else if (idx <= pos_count) {
            val = xstrdup(pos_params[idx - 1]);
        } else {
            *is_set = 0;
            *is_null = 1;
            return NULL;
        }
    } else {
        const char *v = var_get(name);
        if (v == NULL) {
            *is_set = 0;
            *is_null = 1;
            return NULL;
        }
        val = xstrdup(v);
    }
    if (val != NULL && val[0] == '\0') {
        *is_null = 1;
    }
    return val;
}

static char *param_value(const char *name, int *is_set, int *is_null)
{
    if (name[0] == '\0') {
        *is_set = 0;
        *is_null = 1;
        return NULL;
    }
    if ((name[0] == '?' || name[0] == '#' || name[0] == '$' || name[0] == '!' ||
         name[0] == '@' || name[0] == '*' || name[0] == '-' ||
         (name[0] >= '0' && name[0] <= '9')) && name[1] == '\0') {
        return param_value_special(name, is_set, is_null);
    }
    {
        const char *v = var_get(name);
        if (v == NULL) {
            *is_set = 0;
            *is_null = 1;
            return NULL;
        }
        *is_set = 1;
        *is_null = (v[0] == '\0');
        return xstrdup(v);
    }
}

static int fnmatch_here(const char *p, const char *s, int no_slash)
{
    while (*p != '\0') {
        if (*p == '*') {
            while (*p == '*') {
                p++;
            }
            if (*p == '\0') {
                if (no_slash) {
                    return strchr(s, '/') == NULL;
                }
                return 1;
            }
            for (;;) {
                if (fnmatch_here(p, s, no_slash)) {
                    return 1;
                }
                if (*s == '\0' || (no_slash && *s == '/')) {
                    return 0;
                }
                s++;
            }
        }
        if (*p == '?') {
            if (*s == '\0' || (no_slash && *s == '/')) {
                return 0;
            }
            p++;
            s++;
            continue;
        }
        if (*p == '[') {
            const char *q = p + 1;
            int neg = 0;
            int matched = 0;
            char sc = *s;
            if (*q == '!' || *q == '^') {
                neg = 1;
                q++;
            }
            if (*q == ']') {
                q++;
            }
            while (*q != '\0' && *q != ']') {
                if (q[1] == '-' && q[2] != '\0' && q[2] != ']') {
                    if (sc >= q[0] && sc <= q[2]) {
                        matched = 1;
                    }
                    q += 3;
                } else {
                    if (sc == *q) {
                        matched = 1;
                    }
                    q++;
                }
            }
            if (*q != ']') {
                if (*s != '[') {
                    return 0;
                }
                p++;
                s++;
                continue;
            }
            if (sc == '\0') {
                return 0;
            }
            if (matched == neg) {
                return 0;
            }
            p = q + 1;
            s++;
            continue;
        }
        if (*p == '\\' && p[1] != '\0') {
            p++;
        }
        if (*s != *p) {
            return 0;
        }
        p++;
        s++;
    }
    return *s == '\0';
}

static int fnmatch_pattern(const char *pattern, const char *string, int no_slash)
{
    return fnmatch_here(pattern, string, no_slash);
}

/* arithmetic */

typedef struct Arith {
    const char *s;
    size_t pos;
    size_t len;
    int error;
} Arith;

static void arith_skip(Arith *a)
{
    while (a->pos < a->len &&
           (a->s[a->pos] == ' ' || a->s[a->pos] == '\t' || a->s[a->pos] == '\n')) {
        a->pos++;
    }
}

static long arith_or(Arith *a);

static long arith_primary(Arith *a)
{
    long v = 0;
    arith_skip(a);
    if (a->pos >= a->len) {
        a->error = 1;
        return 0;
    }
    if (a->s[a->pos] == '(') {
        a->pos++;
        v = arith_or(a);
        arith_skip(a);
        if (a->pos < a->len && a->s[a->pos] == ')') {
            a->pos++;
        }
        return v;
    }
    if (a->s[a->pos] == '+') {
        a->pos++;
        return arith_primary(a);
    }
    if (a->s[a->pos] == '-') {
        a->pos++;
        return -arith_primary(a);
    }
    if (a->s[a->pos] == '!') {
        a->pos++;
        return !arith_primary(a);
    }
    if (a->s[a->pos] == '~') {
        a->pos++;
        return ~arith_primary(a);
    }
    if (a->s[a->pos] == '$') {
        a->pos++;
        arith_skip(a);
    }
    if ((a->s[a->pos] >= '0' && a->s[a->pos] <= '9')) {
        if (a->s[a->pos] == '0' && a->pos + 1 < a->len &&
            (a->s[a->pos + 1] == 'x' || a->s[a->pos + 1] == 'X')) {
            a->pos += 2;
            while (a->pos < a->len) {
                char c = a->s[a->pos];
                if (c >= '0' && c <= '9') {
                    v = v * 16 + (c - '0');
                } else if (c >= 'a' && c <= 'f') {
                    v = v * 16 + (c - 'a' + 10);
                } else if (c >= 'A' && c <= 'F') {
                    v = v * 16 + (c - 'A' + 10);
                } else {
                    break;
                }
                a->pos++;
            }
            return v;
        }
        while (a->pos < a->len && a->s[a->pos] >= '0' && a->s[a->pos] <= '9') {
            v = v * 10 + (a->s[a->pos] - '0');
            a->pos++;
        }
        return v;
    }
    if (is_name_start((unsigned char)a->s[a->pos])) {
        size_t start = a->pos;
        char name[128];
        const char *val;
        while (a->pos < a->len && is_name_char((unsigned char)a->s[a->pos])) {
            a->pos++;
        }
        {
            size_t n = a->pos - start;
            if (n >= sizeof(name)) {
                n = sizeof(name) - 1;
            }
            memcpy(name, a->s + start, n);
            name[n] = '\0';
        }
        val = var_get(name);
        if (val == NULL || val[0] == '\0') {
            return 0;
        }
        return atoi(val);
    }
    a->error = 1;
    return 0;
}

static long arith_mul(Arith *a)
{
    long v = arith_primary(a);
    for (;;) {
        arith_skip(a);
        if (a->pos >= a->len) {
            return v;
        }
        if (a->s[a->pos] == '*') {
            a->pos++;
            v = v * arith_primary(a);
        } else if (a->s[a->pos] == '/') {
            long r;
            a->pos++;
            r = arith_primary(a);
            v = r == 0 ? 0 : v / r;
        } else if (a->s[a->pos] == '%') {
            long r;
            a->pos++;
            r = arith_primary(a);
            v = r == 0 ? 0 : v % r;
        } else {
            return v;
        }
    }
}

static long arith_add(Arith *a)
{
    long v = arith_mul(a);
    for (;;) {
        arith_skip(a);
        if (a->pos >= a->len) {
            return v;
        }
        if (a->s[a->pos] == '+') {
            a->pos++;
            v += arith_mul(a);
        } else if (a->s[a->pos] == '-') {
            a->pos++;
            v -= arith_mul(a);
        } else {
            return v;
        }
    }
}

static long arith_cmp(Arith *a)
{
    long v = arith_add(a);
    for (;;) {
        arith_skip(a);
        if (a->pos >= a->len) {
            return v;
        }
        if (a->pos + 1 < a->len && a->s[a->pos] == '<' && a->s[a->pos + 1] == '=') {
            a->pos += 2;
            v = (v <= arith_add(a));
        } else if (a->pos + 1 < a->len && a->s[a->pos] == '>' && a->s[a->pos + 1] == '=') {
            a->pos += 2;
            v = (v >= arith_add(a));
        } else if (a->s[a->pos] == '<') {
            a->pos++;
            v = (v < arith_add(a));
        } else if (a->s[a->pos] == '>') {
            a->pos++;
            v = (v > arith_add(a));
        } else if (a->pos + 1 < a->len && a->s[a->pos] == '=' && a->s[a->pos + 1] == '=') {
            a->pos += 2;
            v = (v == arith_add(a));
        } else if (a->pos + 1 < a->len && a->s[a->pos] == '!' && a->s[a->pos + 1] == '=') {
            a->pos += 2;
            v = (v != arith_add(a));
        } else {
            return v;
        }
    }
}

static long arith_and(Arith *a)
{
    long v = arith_cmp(a);
    for (;;) {
        arith_skip(a);
        if (a->pos + 1 < a->len && a->s[a->pos] == '&' && a->s[a->pos + 1] == '&') {
            long r;
            a->pos += 2;
            r = arith_cmp(a);
            v = (v && r);
        } else {
            return v;
        }
    }
}

static long arith_or(Arith *a)
{
    long v = arith_and(a);
    for (;;) {
        arith_skip(a);
        if (a->pos + 1 < a->len && a->s[a->pos] == '|' && a->s[a->pos + 1] == '|') {
            long r;
            a->pos += 2;
            r = arith_and(a);
            v = (v || r);
        } else {
            return v;
        }
    }
}

static long eval_arith(const char *expr, size_t len)
{
    Arith a;
    char *copy = xstrndup(expr, len);
    long v;
    a.s = copy;
    a.pos = 0;
    a.len = len;
    a.error = 0;
    v = arith_or(&a);
    free(copy);
    return v;
}

static void qs_put_value(QStr *qs, char *val, int quoted)
{
    unsigned char flag = quoted ? 1 : 0;
    size_t i;
    if (val == NULL) {
        return;
    }
    for (i = 0; val[i] != '\0'; i++) {
        qs_put(qs, val[i], flag);
    }
    free(val);
}

static char *capture_command(const char *cmd, int *exit_status);

static void expand_dollar(const char *s, size_t end, size_t *ip, QStr *qs, int quoted);

static void expand_backtick(const char *s, size_t end, size_t *ip, QStr *qs, int quoted)
{
    size_t i = *ip + 1;
    Buf inner;
    size_t close;
    char *out;

    buf_init(&inner);
    while (i < end && s[i] != '`') {
        if (s[i] == '\\' && i + 1 < end &&
            (s[i + 1] == '`' || s[i + 1] == '$' || s[i + 1] == '\\')) {
            buf_putc(&inner, s[i + 1]);
            i += 2;
            continue;
        }
        buf_putc(&inner, s[i]);
        i++;
    }
    close = (i < end) ? i + 1 : end;
    {
        char *cmd = buf_take(&inner);
        int st = 0;
        out = capture_command(cmd, &st);
        last_status = st;
        free(cmd);
    }
    {
        unsigned char flag = quoted ? 1 : 0;
        size_t k;
        for (k = 0; out != NULL && out[k] != '\0'; k++) {
            qs_put(qs, out[k], flag);
        }
    }
    free(out);
    *ip = close;
}

static void expand_brace_content(const char *content, size_t len, QStr *qs, int quoted)
{
    size_t i = 0;
    size_t name_start;
    size_t name_len;
    char name[128];
    int set = 0;
    int is_null = 0;
    char *val;

    if (len == 0) {
        return;
    }
    if (content[0] == '#') {
        if (len == 1) {
            val = param_value("#", &set, &is_null);
            qs_put_value(qs, val, quoted);
            return;
        }
        {
            size_t j = 1;
            size_t ns = 1;
            char lname[128];
            char *lval;
            if (content[j] == '?' || content[j] == '#' || content[j] == '$' ||
                content[j] == '!' || content[j] == '@' || content[j] == '*' ||
                content[j] == '-' || (content[j] >= '0' && content[j] <= '9')) {
                ns = 1;
                j = 2;
            } else if (is_name_start((unsigned char)content[j])) {
                j = 1;
                while (j < len && is_name_char((unsigned char)content[j])) {
                    j++;
                }
                ns = j - 1;
            }
            if (j != len && j != 1 + ns) {
                /* fall through to normal variable handling below */
            } else {
                if (ns >= sizeof(lname)) {
                    ns = sizeof(lname) - 1;
                }
                memcpy(lname, content + 1, ns);
                lname[ns] = '\0';
                lval = param_value(lname, &set, &is_null);
                {
                    char buf[32];
                    long l = lval != NULL ? (long)strlen(lval) : 0;
                    snprintf(buf, sizeof(buf), "%ld", l);
                    for (const char *p = buf; *p != '\0'; p++) {
                        qs_put(qs, *p, quoted ? 1 : 0);
                    }
                }
                free(lval);
                return;
            }
        }
    }
    name_start = 0;
    name_len = 0;
    if (content[0] == '?' || content[0] == '#' || content[0] == '$' ||
        content[0] == '!' || content[0] == '@' || content[0] == '*' ||
        content[0] == '-' || (content[0] >= '0' && content[0] <= '9')) {
        name_len = 1;
    } else if (is_name_start((unsigned char)content[0])) {
        name_len = 1;
        while (name_len < len && is_name_char((unsigned char)content[name_len])) {
            name_len++;
        }
    } else {
        return;
    }
    if (name_len >= sizeof(name)) {
        name_len = sizeof(name) - 1;
    }
    memcpy(name, content + name_start, name_len);
    name[name_len] = '\0';
    i = name_len;
    val = param_value(name, &set, &is_null);
    if (i >= len) {
        qs_put_value(qs, val, quoted);
        return;
    }
    {
        int colon = 0;
        char op;
        const char *word;
        size_t word_len;
        if (content[i] == ':') {
            colon = 1;
            i++;
        }
        if (i >= len) {
            qs_put_value(qs, val, quoted);
            return;
        }
        op = content[i];
        i++;
        word = content + i;
        word_len = len - i;

        if (op == '-' || op == '=' || op == '?' || op == '+') {
            int cond = colon ? (!set || is_null) : (!set);
            char *wstr = NULL;
            if (op == '-' || op == '=' || op == '?') {
                if (cond) {
                    char *raw = xstrndup(word, word_len);
                    wstr = expand_to_string(raw);
                    free(raw);
                }
            } else {
                if (!cond) {
                    char *raw = xstrndup(word, word_len);
                    wstr = expand_to_string(raw);
                    free(raw);
                }
            }
            if (op == '-') {
                if (cond) {
                    qs_put_value(qs, wstr, quoted);
                } else {
                    qs_put_value(qs, val, quoted);
                }
                return;
            }
            if (op == '=') {
                if (cond) {
                    var_set_keep_export(name, wstr != NULL ? wstr : "");
                    qs_put_value(qs, wstr, quoted);
                } else {
                    qs_put_value(qs, val, quoted);
                }
                return;
            }
            if (op == '?') {
                if (cond) {
                    err_printf("sh: %s: %s\n", name,
                               wstr != NULL && *wstr != '\0' ? wstr : "parameter not set");
                    free(val);
                    free(wstr);
                    v7_exit(1);
                }
                qs_put_value(qs, val, quoted);
                return;
            }
            /* '+' */
            if (cond) {
                free(wstr);
            } else {
                qs_put_value(qs, wstr, quoted);
            }
            free(val);
            return;
        }
        if (op == '#' || op == '%') {
            int longest = 0;
            size_t plen;
            char *pat;
            const char *v = val != NULL ? val : "";
            size_t vlen = strlen(v);
            if (i < len && content[i] == op) {
                longest = 1;
                i++;
                word = content + i;
                word_len = len - i;
            }
            pat = xstrndup(word, word_len);
            plen = strlen(pat);
            if (op == '#') {
                size_t k;
                int done = 0;
                if (longest) {
                    for (k = vlen + 1; k-- > 0;) {
                        char *sub = xstrndup(v, k);
                        if (fnmatch_pattern(pat, sub, 0)) {
                            for (size_t z = k; z < vlen; z++) {
                                qs_put(qs, v[z], quoted ? 1 : 0);
                            }
                            done = 1;
                            free(sub);
                            break;
                        }
                        free(sub);
                    }
                } else {
                    for (k = 0; k <= vlen; k++) {
                        char *sub = xstrndup(v, k);
                        if (fnmatch_pattern(pat, sub, 0)) {
                            for (size_t z = k; z < vlen; z++) {
                                qs_put(qs, v[z], quoted ? 1 : 0);
                            }
                            done = 1;
                            free(sub);
                            break;
                        }
                        free(sub);
                    }
                }
                if (!done) {
                    qs_put_value(qs, xstrdup(v), quoted);
                }
            } else {
                size_t k;
                int done = 0;
                if (longest) {
                    for (k = vlen + 1; k-- > 0;) {
                        const char *sub = v + (vlen - k);
                        if (fnmatch_pattern(pat, sub, 0)) {
                            for (size_t z = 0; z < vlen - k; z++) {
                                qs_put(qs, v[z], quoted ? 1 : 0);
                            }
                            done = 1;
                            break;
                        }
                    }
                } else {
                    for (k = 0; k <= vlen; k++) {
                        const char *sub = v + (vlen - k);
                        if (fnmatch_pattern(pat, sub, 0)) {
                            for (size_t z = 0; z < vlen - k; z++) {
                                qs_put(qs, v[z], quoted ? 1 : 0);
                            }
                            done = 1;
                            break;
                        }
                    }
                }
                if (!done) {
                    qs_put_value(qs, xstrdup(v), quoted);
                }
            }
            (void)plen;
            free(pat);
            free(val);
            return;
        }
        qs_put_value(qs, val, quoted);
    }
}

static void expand_dollar(const char *s, size_t end, size_t *ip, QStr *qs, int quoted)
{
    size_t i = *ip;
    char c;

    if (i + 1 >= end) {
        qs_put(qs, '$', quoted ? 1 : 0);
        *ip = i + 1;
        return;
    }
    c = s[i + 1];
    if (c == '(') {
            if (i + 2 < end && s[i + 2] == '(') {
            size_t p = i + 1;
            int depth = 0;
            int found = 0;
            size_t close = end;
            while (p < end) {
                char d = s[p];
                if (d == '\'') {
                    p++;
                    while (p < end && s[p] != '\'') p++;
                    if (p < end) p++;
                    continue;
                }
                if (d == '"') {
                    p++;
                    while (p < end && s[p] != '"') {
                        if (s[p] == '\\' && p + 1 < end) p += 2; else p++;
                    }
                    if (p < end) p++;
                    continue;
                }
                if (d == '(') {
                    depth++;
                    p++;
                } else if (d == ')') {
                    depth--;
                    p++;
                    if (depth == 0) {
                        close = p;
                        found = 1;
                        break;
                    }
                } else {
                    p++;
                }
            }
            if (!found) {
                *ip = end;
                return;
            }
            {
                size_t expr_start = i + 3;
                size_t expr_end = close >= 2 ? close - 2 : i + 3;
                long v;
                char buf[32];
                if (expr_end < expr_start) {
                    expr_end = expr_start;
                }
                v = eval_arith(s + expr_start, expr_end - expr_start);
                snprintf(buf, sizeof(buf), "%ld", v);
                for (const char *q = buf; *q != '\0'; q++) {
                    qs_put(qs, *q, quoted ? 1 : 0);
                }
            }
            *ip = close;
            return;
        }
        {
            size_t p = i + 1;
            int depth = 0;
            int found = 0;
            size_t close = end;
            while (p < end) {
                char d = s[p];
                if (d == '\\' && p + 1 < end) {
                    p += 2;
                    continue;
                }
                if (d == '\'') {
                    p++;
                    while (p < end && s[p] != '\'') p++;
                    if (p < end) p++;
                    continue;
                }
                if (d == '"') {
                    p++;
                    while (p < end && s[p] != '"') {
                        if (s[p] == '\\' && p + 1 < end) p += 2; else p++;
                    }
                    if (p < end) p++;
                    continue;
                }
                if (d == '`') {
                    p++;
                    while (p < end && s[p] != '`') {
                        if (s[p] == '\\' && p + 1 < end) p += 2; else p++;
                    }
                    if (p < end) p++;
                    continue;
                }
                if (d == '(') {
                    depth++;
                    p++;
                } else if (d == ')') {
                    depth--;
                    p++;
                    if (depth == 0) {
                        close = p;
                        found = 1;
                        break;
                    }
                } else {
                    p++;
                }
            }
            if (!found) {
                *ip = end;
                return;
            }
            {
                char *cmd = xstrndup(s + i + 2, close - i - 3);
                int st = 0;
                char *out = capture_command(cmd, &st);
                unsigned char flag = quoted ? 1 : 0;
                size_t k;
                last_status = st;
                for (k = 0; out != NULL && out[k] != '\0'; k++) {
                    qs_put(qs, out[k], flag);
                }
                free(out);
                free(cmd);
            }
            *ip = close;
            return;
        }
    }
    if (c == '{') {
        size_t p = i + 1;
        int depth = 0;
        int found = 0;
        size_t close = end;
        while (p < end) {
            char d = s[p];
            if (d == '\'') {
                p++;
                while (p < end && s[p] != '\'') p++;
                if (p < end) p++;
                continue;
            }
            if (d == '"') {
                p++;
                while (p < end && s[p] != '"') {
                    if (s[p] == '\\' && p + 1 < end) p += 2; else p++;
                }
                if (p < end) p++;
                continue;
            }
            if (d == '{') {
                depth++;
                p++;
            } else if (d == '}') {
                depth--;
                p++;
                if (depth == 0) {
                    close = p;
                    found = 1;
                    break;
                }
            } else {
                p++;
            }
        }
        if (!found) {
            *ip = end;
            return;
        }
        expand_brace_content(s + i + 2, close - i - 3, qs, quoted);
        *ip = close;
        return;
    }
    if (is_name_start((unsigned char)c)) {
        size_t p = i + 1;
        char name[128];
        size_t n;
        int set = 0;
        int is_null = 0;
        char *val;
        while (p < end && is_name_char((unsigned char)s[p])) {
            p++;
        }
        n = p - (i + 1);
        if (n >= sizeof(name)) n = sizeof(name) - 1;
        memcpy(name, s + i + 1, n);
        name[n] = '\0';
        val = param_value(name, &set, &is_null);
        if (!set && opt_nounset) {
            err_printf("sh: %s: parameter not set\n", name);
            shell_exit(1);
        }
        qs_put_value(qs, val, quoted);
        *ip = p;
        return;
    }
    if (c == '?' || c == '#' || c == '$' || c == '!' || c == '@' || c == '*' ||
        c == '-' || (c >= '0' && c <= '9')) {
        char name[2];
        int set = 0;
        int is_null = 0;
        char *val;
        name[0] = c;
        name[1] = '\0';
        val = param_value(name, &set, &is_null);
        if (!set && opt_nounset && c >= '0' && c <= '9') {
            err_printf("sh: %s: parameter not set\n", name);
            shell_exit(1);
        }
        qs_put_value(qs, val, quoted);
        *ip = i + 2;
        return;
    }
    qs_put(qs, '$', quoted ? 1 : 0);
    *ip = i + 1;
}

static void expand_segment(const char *s, size_t end, size_t *ip, QStr *qs, int ctx)
{
    while (*ip < end) {
        char c = s[*ip];
        if (ctx == 0) {
            if (c == '"') {
                (*ip)++;
                qs_mark(qs);
                expand_segment(s, end, ip, qs, 1);
                continue;
            }
            if (c == '\'') {
                (*ip)++;
                qs_mark(qs);
                while (*ip < end && s[*ip] != '\'') {
                    qs_put(qs, s[*ip], 1);
                    (*ip)++;
                }
                if (*ip < end) {
                    (*ip)++;
                }
                continue;
            }
            if (c == '\\') {
                (*ip)++;
                if (*ip < end) {
                    if (s[*ip] != '\n') {
                        qs_put(qs, s[*ip], 1);
                    }
                    (*ip)++;
                }
                continue;
            }
        } else {
            if (c == '"') {
                (*ip)++;
                return;
            }
            if (c == '\\') {
                if (*ip + 1 < end) {
                    char nx = s[*ip + 1];
                    if (nx == '$' || nx == '`' || nx == '"' || nx == '\\') {
                        qs_put(qs, nx, 1);
                        *ip += 2;
                        continue;
                    }
                    if (nx == '\n') {
                        *ip += 2;
                        continue;
                    }
                }
                qs_put(qs, c, 1);
                (*ip)++;
                continue;
            }
        }
        if (c == '$') {
            expand_dollar(s, end, ip, qs, ctx == 1);
            continue;
        }
        if (c == '`') {
            expand_backtick(s, end, ip, qs, ctx == 1);
            continue;
        }
        qs_put(qs, c, ctx == 1 ? 1 : 0);
        (*ip)++;
    }
}

static char *expand_to_string(const char *raw)
{
    QStr qs;
    size_t ip = 0;
    size_t len = strlen(raw);
    qs_init(&qs);
    expand_segment(raw, len, &ip, &qs, 0);
    free(qs.q);
    return qs_plain(&qs);
}

typedef struct Field {
    char *s;
    unsigned char *q;
    size_t len;
} Field;

typedef struct FieldVec {
    Field *items;
    int len;
    int cap;
} FieldVec;

static void fv_push(FieldVec *fv, char *s, unsigned char *q, size_t len)
{
    if (fv->len == fv->cap) {
        int cap = fv->cap == 0 ? 8 : fv->cap * 2;
        Field *items = (Field *)xmalloc((size_t)cap * sizeof(Field));
        if (fv->items != NULL) {
            memcpy(items, fv->items, (size_t)fv->len * sizeof(Field));
            free(fv->items);
        }
        fv->items = items;
        fv->cap = cap;
    }
    fv->items[fv->len].s = s;
    fv->items[fv->len].q = q;
    fv->items[fv->len].len = len;
    fv->len++;
}

static void split_qstr(QStr *qs, FieldVec *fv)
{
    const char *ifs = var_get("IFS");
    Buf cur;
    Buf qcur;
    int cur_has = 0;
    size_t i;

    if (ifs == NULL) {
        ifs = " \t\n";
    }
    buf_init(&cur);
    buf_init(&qcur);
    for (i = 0; i < qs->len; i++) {
        unsigned char q = qs->q[i];
        char c = qs->s[i];
        if (q == 2) {
            cur_has = 1;
            continue;
        }
        if (q == 0 && strchr(ifs, c) != NULL) {
            if (cur_has || cur.len > 0) {
                size_t n = cur.len;
                char *s = (char *)xmalloc(n + 1);
                unsigned char *qa = (unsigned char *)xmalloc(n + 1);
                memcpy(s, cur.data, n);
                s[n] = '\0';
                memcpy(qa, qcur.data, n);
                qa[n] = 0;
                fv_push(fv, s, qa, n);
                buf_clear(&cur);
                buf_clear(&qcur);
                cur_has = 0;
            }
            continue;
        }
        buf_putc(&cur, c);
        buf_putc(&qcur, (char)q);
        cur_has = 1;
    }
    if (cur_has || cur.len > 0) {
        size_t n = cur.len;
        char *s = (char *)xmalloc(n + 1);
        unsigned char *qa = (unsigned char *)xmalloc(n + 1);
        memcpy(s, cur.data, n);
        s[n] = '\0';
        memcpy(qa, qcur.data, n);
        qa[n] = 0;
        fv_push(fv, s, qa, n);
    }
    free(cur.data);
    free(qcur.data);
}

static int field_has_glob(Field *f)
{
    size_t i;
    for (i = 0; i < f->len; i++) {
        if (f->q[i] == 0 && (f->s[i] == '*' || f->s[i] == '?' || f->s[i] == '[')) {
            return 1;
        }
    }
    return 0;
}

static char *field_escape_pattern(Field *f)
{
    Buf b;
    size_t i;
    buf_init(&b);
    for (i = 0; i < f->len; i++) {
        if (f->q[i] != 0 &&
            (f->s[i] == '*' || f->s[i] == '?' || f->s[i] == '[' || f->s[i] == '\\')) {
            buf_putc(&b, '\\');
        }
        buf_putc(&b, f->s[i]);
    }
    return buf_take(&b);
}

static int glob_string_cmp(const void *a, const void *b)
{
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void glob_field(Field *f, StrVec *out)
{
    char *pat;
    const char *slash;
    char *dir;
    char *base;

    if (!field_has_glob(f)) {
        char *copy = (char *)xmalloc(f->len + 1);
        memcpy(copy, f->s, f->len);
        copy[f->len] = '\0';
        sv_push_take(out, copy);
        return;
    }
    pat = field_escape_pattern(f);
    slash = strrchr(pat, '/');
    if (slash != NULL) {
        size_t dlen = (size_t)(slash - pat);
        dir = dlen == 0 ? xstrdup("/") : xstrndup(pat, dlen);
        base = xstrdup(slash + 1);
    } else {
        dir = xstrdup(".");
        base = xstrdup(pat);
    }
    if (strchr(dir, '*') != NULL || strchr(dir, '?') != NULL || strchr(dir, '[') != NULL) {
        sv_push_take(out, pat);
        free(dir);
        free(base);
        return;
    }
    {
        int fd = v7_open(dir, V7_O_RDONLY);
        StrVec matches;
        sv_init(&matches);
        if (fd >= 0) {
            struct v7_direct de;
            while (v7_read(fd, &de, sizeof(de)) == (int)sizeof(de)) {
                char name[15];
                size_t n = 0;
                if (de.d_ino == 0) {
                    continue;
                }
                while (n < 14 && de.d_name[n] != '\0') {
                    name[n] = de.d_name[n];
                    n++;
                }
                name[n] = '\0';
                if (name[0] == '\0' || (name[0] == '.' && name[1] == '\0')) {
                    continue;
                }
                if (fnmatch_pattern(base, name, 1)) {
                    Buf b;
                    buf_init(&b);
                    if (slash != NULL) {
                        buf_puts(&b, dir);
                        if (b.len == 0 || b.data[b.len - 1] != '/') {
                            buf_putc(&b, '/');
                        }
                    }
                    buf_puts(&b, name);
                    sv_push_take(&matches, buf_take(&b));
                }
            }
            v7_close(fd);
        }
        if (matches.len == 0) {
            sv_push_take(out, pat);
        } else {
            int i;
            qsort(matches.items, (size_t)matches.len, sizeof(char *), glob_string_cmp);
            for (i = 0; i < matches.len; i++) {
                sv_push_take(out, matches.items[i]);
            }
            free(matches.items);
        }
    }
    free(dir);
    free(base);
}

static void expand_word_to_fields(const char *raw, StrVec *out)
{
    QStr qs;
    size_t ip = 0;
    size_t len = strlen(raw);
    FieldVec fv;
    int i;

    fv.items = NULL;
    fv.len = 0;
    fv.cap = 0;
    if (strcmp(raw, "\"$@\"") == 0) {
        int k;
        for (k = 0; k < pos_count; k++) {
            size_t n = strlen(pos_params[k]);
            char *fs = (char *)xmalloc(n + 1);
            unsigned char *fq = (unsigned char *)xmalloc(n + 1);
            memcpy(fs, pos_params[k], n + 1);
            memset(fq, 1, n + 1);
            fv_push(&fv, fs, fq, n);
        }
    } else {
        qs_init(&qs);
        expand_segment(raw, len, &ip, &qs, 0);
        split_qstr(&qs, &fv);
        free(qs.s);
        free(qs.q);
    }
    for (i = 0; i < fv.len; i++) {
        glob_field(&fv.items[i], out);
        free(fv.items[i].s);
        free(fv.items[i].q);
    }
    free(fv.items);
}

static char *expand_heredoc(const char *body)
{
    QStr qs;
    size_t ip = 0;
    size_t len = strlen(body);
    qs_init(&qs);
    while (ip < len) {
        char c = body[ip];
        if (c == '\\' && ip + 1 < len) {
            char nx = body[ip + 1];
            if (nx == '$' || nx == '`' || nx == '\\') {
                qs_put(&qs, nx, 1);
                ip += 2;
                continue;
            }
            if (nx == '\n') {
                ip += 2;
                continue;
            }
        }
        if (c == '$') {
            expand_dollar(body, len, &ip, &qs, 1);
            continue;
        }
        if (c == '`') {
            expand_backtick(body, len, &ip, &qs, 1);
            continue;
        }
        qs_put(&qs, c, 1);
        ip++;
    }
    free(qs.q);
    return qs_plain(&qs);
}

static char *capture_command(const char *cmd, int *exit_status)
{
    int pfd[2];
    int pid;
    Buf out;
    char tmp[256];
    int n;
    int st = 0;
    int status = 0;

    if (v7_pipe(pfd) < 0) {
        if (exit_status != NULL) *exit_status = 1;
        return xstrdup("");
    }
    pid = v7_fork();
    if (pid == 0) {
        int cs;
        v7_close(pfd[0]);
        if (pfd[1] != 1) {
            v7_dup2(pfd[1], 1);
            v7_close(pfd[1]);
        }
        cs = eval_text(cmd, strlen(cmd));
        v7_exit(cs);
    }
    if (pid < 0) {
        v7_close(pfd[0]);
        v7_close(pfd[1]);
        if (exit_status != NULL) *exit_status = 1;
        return xstrdup("");
    }
    v7_close(pfd[1]);
    buf_init(&out);
    while ((n = v7_read(pfd[0], tmp, sizeof(tmp))) > 0) {
        buf_putn(&out, tmp, (size_t)n);
    }
    v7_close(pfd[0]);
    while (v7_wait(&st) >= 0) {
        /* wait for our child */
    }
    status = (st & 0x7f) == 0 ? ((st >> 8) & 0xff) : (128 + (st & 0x7f));
    while (out.len > 0 && out.data[out.len - 1] == '\n') {
        out.len--;
    }
    if (out.data != NULL) {
        out.data[out.len] = '\0';
    }
    if (exit_status != NULL) {
        *exit_status = status;
    }
    return out.data != NULL ? out.data : xstrdup("");
}

/* ------------------------------------------------------------------ */
/* redirection, environment, process helpers                           */
/* ------------------------------------------------------------------ */

typedef struct SavedFd {
    int fd;
    int orig;
} SavedFd;

typedef struct SavedFds {
    SavedFd items[16];
    int n;
} SavedFds;

static void save_fd(SavedFds *s, int fd)
{
    int i;
    int dup;
    if (s == NULL || fd < 0 || fd >= 16) {
        return;
    }
    for (i = 0; i < s->n; i++) {
        if (s->items[i].fd == fd) {
            return;
        }
    }
    dup = v7_dup(fd);
    s->items[s->n].fd = fd;
    s->items[s->n].orig = dup;
    s->n++;
}

static void restore_fds(SavedFds *s)
{
    int i;
    if (s == NULL) {
        return;
    }
    for (i = s->n - 1; i >= 0; i--) {
        if (s->items[i].orig >= 0) {
            v7_dup2(s->items[i].orig, s->items[i].fd);
            v7_close(s->items[i].orig);
        } else {
            v7_close(s->items[i].fd);
        }
    }
    s->n = 0;
}

static int all_digits(const char *s)
{
    if (s == NULL || *s == '\0') {
        return 0;
    }
    for (; *s != '\0'; s++) {
        if (*s < '0' || *s > '9') {
            return 0;
        }
    }
    return 1;
}

static int apply_redirs(Redir *r, SavedFds *save)
{
    for (; r != NULL; r = r->next) {
        int target = r->fd;
        int is_in = (r->type == T_LT || r->type == T_LTAMP ||
                     r->type == T_LTGT || r->type == T_DLT ||
                     r->type == T_DLT_DASH);
        char *name;

        if (target < 0) {
            target = is_in ? 0 : 1;
        }
        if (save != NULL) {
            save_fd(save, target);
        }
        if (r->type == T_DLT || r->type == T_DLT_DASH) {
            int pfd[2];
            char *body;
            size_t off = 0;
            size_t blen;
            if (r->hd_body == NULL) {
                body = xstrdup("");
            } else if (r->hd_quoted) {
                body = xstrdup(r->hd_body);
            } else {
                body = expand_heredoc(r->hd_body);
            }
            blen = strlen(body);
            if (v7_pipe(pfd) < 0) {
                free(body);
                err_printf("sh: cannot create here-document\n");
                return -1;
            }
            while (off < blen) {
                int n = v7_write(pfd[1], body + off, blen - off);
                if (n <= 0) {
                    break;
                }
                off += (size_t)n;
            }
            v7_close(pfd[1]);
            free(body);
            if (pfd[0] != target) {
                v7_dup2(pfd[0], target);
                v7_close(pfd[0]);
            }
            continue;
        }
        name = expand_to_string(r->word);
        if (r->type == T_GTAMP || r->type == T_LTAMP) {
            if (strcmp(name, "-") == 0) {
                v7_close(target);
                free(name);
                continue;
            }
            if (all_digits(name)) {
                int src = atoi(name);
                if (src != target) {
                    v7_dup2(src, target);
                }
                free(name);
                continue;
            }
            /* fall through: treat as file for stdout+stderr */
            if (r->type == T_GTAMP) {
                int fd2 = v7_creat(name, 0666);
                if (fd2 < 0) {
                    err_printf("sh: cannot redirect to %s\n", name);
                    free(name);
                    return -1;
                }
                if (target != fd2) {
                    v7_dup2(fd2, target);
                    if (fd2 != target) v7_close(fd2);
                    save_fd(save, 2);
                    if (target == 1) {
                        v7_dup2(1, 2);
                    }
                }
                free(name);
                continue;
            }
        }
        if (name == NULL || name[0] == '\0') {
            err_printf("sh: missing redirection target\n");
            free(name);
            return -1;
        }
        {
            int fd = -1;
            if (r->type == T_LT) {
                fd = v7_open(name, V7_O_RDONLY);
            } else if (r->type == T_GT) {
                if (opt_noclobber) {
                    struct v7_stat st;
                    if (v7_stat(name, &st) == 0) {
                        err_printf("sh: %s: cannot overwrite existing file\n", name);
                        free(name);
                        return -1;
                    }
                }
                fd = v7_creat(name, 0666);
            } else if (r->type == T_GTBAR) {
                fd = v7_creat(name, 0666);
            } else if (r->type == T_DGT) {
                fd = v7_open(name, V7_O_WRONLY);
                if (fd < 0) {
                    fd = v7_creat(name, 0666);
                } else {
                    v7_lseek(fd, 0, 2);
                }
            } else if (r->type == T_LTGT) {
                fd = v7_open(name, V7_O_RDWR);
                if (fd < 0) {
                    fd = v7_creat(name, 0666);
                }
            }
            if (fd < 0) {
                err_printf("sh: cannot open %s\n", name);
                free(name);
                return -1;
            }
            if (fd != target) {
                v7_dup2(fd, target);
                v7_close(fd);
            }
        }
        free(name);
    }
    return 0;
}

typedef struct AssignVal {
    char *name;
    char *value;
} AssignVal;

static char **build_envp(AssignVal *extras, int nextras)
{
    int count = 0;
    int i;
    Var *v;
    char **envp;
    int idx = 0;

    for (v = g_vars; v != NULL; v = v->next) {
        if (!v->exported) {
            continue;
        }
        {
            int skip = 0;
            for (i = 0; i < nextras; i++) {
                if (strcmp(extras[i].name, v->name) == 0) {
                    skip = 1;
                    break;
                }
            }
            if (!skip) {
                count++;
            }
        }
    }
    count += nextras;
    envp = (char **)xmalloc((size_t)(count + 1) * sizeof(char *));
    for (v = g_vars; v != NULL; v = v->next) {
        int skip = 0;
        Buf b;
        if (!v->exported) {
            continue;
        }
        for (i = 0; i < nextras; i++) {
            if (strcmp(extras[i].name, v->name) == 0) {
                skip = 1;
                break;
            }
        }
        if (skip) {
            continue;
        }
        buf_init(&b);
        buf_puts(&b, v->name);
        buf_putc(&b, '=');
        buf_puts(&b, v->value);
        envp[idx++] = buf_take(&b);
    }
    for (i = 0; i < nextras; i++) {
        Buf b;
        buf_init(&b);
        buf_puts(&b, extras[i].name);
        buf_putc(&b, '=');
        buf_puts(&b, extras[i].value);
        envp[idx++] = buf_take(&b);
    }
    envp[idx] = NULL;
    return envp;
}

static void free_envp(char **envp)
{
    int i;
    if (envp == NULL) {
        return;
    }
    for (i = 0; envp[i] != NULL; i++) {
        free(envp[i]);
    }
    free(envp);
}

static void exec_external(char **argv, char **envp)
{
    const char *cmd = argv[0];
    if (strchr(cmd, '/') != NULL) {
        v7_execve(cmd, argv, envp);
        return;
    }
    {
        const char *path = var_get("PATH");
        const char *p;
        if (path == NULL || *path == '\0') {
            path = "/usr/bin:/bin";
        }
        p = path;
        while (*p != '\0') {
            const char *colon = strchr(p, ':');
            size_t plen = colon != NULL ? (size_t)(colon - p) : strlen(p);
            Buf cand;
            buf_init(&cand);
            if (plen > 0) {
                buf_putn(&cand, p, plen);
                buf_putc(&cand, '/');
            }
            buf_puts(&cand, cmd);
            v7_execve(cand.data, argv, envp);
            free(cand.data);
            if (colon == NULL) {
                break;
            }
            p = colon + 1;
        }
    }
}

static int convert_wait_status(int st)
{
    int sig = st & 0x7f;
    if (sig == 0) {
        return (st >> 8) & 0xff;
    }
    return 128 + sig;
}

static int wait_for_pid(int pid)
{
    int st = 0;
    int w;
    for (;;) {
        w = v7_wait(&st);
        if (w < 0) {
            return 1;
        }
        if (w == pid) {
            return convert_wait_status(st);
        }
    }
}

static int eval_in_current(const char *text, size_t len);

static void run_exit_trap(void)
{
    if (exit_trap_done || exit_trap_running) {
        return;
    }
    exit_trap_done = 1;
    if (traps[0] != NULL && traps[0][0] != '\0') {
        char *t = xstrdup(traps[0]);
        exit_trap_running = 1;
        (void)eval_in_current(t, strlen(t));
        exit_trap_running = 0;
        free(t);
    }
}

static void shell_exit(int status)
{
    last_status = status & 0xff;
    run_exit_trap();
    v7_exit(status & 0xff);
}

/* ------------------------------------------------------------------ */
/* builtins                                                            */
/* ------------------------------------------------------------------ */

static int is_builtin_name(const char *name)
{
    static const char *const list[] = {
        ":", ".", "source", "break", "cd", "command", "continue", "echo",
        "eval", "exec", "exit", "export", "false", "getopts", "kill", "local",
        "printf", "pwd", "read", "readonly", "return", "set", "shift", "test",
        "[", "trap", "true", "type", "umask", "unset", "wait", NULL
    };
    int i;
    for (i = 0; list[i] != NULL; i++) {
        if (strcmp(list[i], name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int parse_long_dec(const char *s, long *out)
{
    int neg = 0;
    long v = 0;
    if (s == NULL) {
        return 0;
    }
    while (*s == ' ' || *s == '\t') s++;
    if (*s == '-') {
        neg = 1;
        s++;
    } else if (*s == '+') {
        s++;
    }
    if (*s == '\0') {
        *out = 0;
        return 1;
    }
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + (*s - '0');
        s++;
    }
    while (*s == ' ' || *s == '\t') s++;
    if (*s != '\0') {
        return 0;
    }
    *out = neg ? -v : v;
    return 1;
}

static void print_out_str(const char *s)
{
    wr_str(1, s);
}

static int builtin_echo(int argc, char **argv)
{
    int i = 1;
    int newline = 1;
    if (i < argc && strcmp(argv[i], "-n") == 0) {
        newline = 0;
        i++;
    }
    for (; i < argc; i++) {
        if (i > (newline ? 1 : 2)) {
            print_out_str(" ");
        }
        print_out_str(argv[i]);
    }
    if (newline) {
        print_out_str("\n");
    }
    return 0;
}

static size_t unescape_fmt(const char *src, char *dst, size_t cap)
{
    size_t out = 0;
    while (*src != '\0' && out + 1 < cap) {
        if (*src != '\\') {
            dst[out++] = *src++;
            continue;
        }
        src++;
        switch (*src) {
        case 'n': dst[out++] = '\n'; src++; break;
        case 't': dst[out++] = '\t'; src++; break;
        case 'r': dst[out++] = '\r'; src++; break;
        case 'b': dst[out++] = '\b'; src++; break;
        case 'f': dst[out++] = '\f'; src++; break;
        case 'v': dst[out++] = '\v'; src++; break;
        case 'a': dst[out++] = '\a'; src++; break;
        case '\\': dst[out++] = '\\'; src++; break;
        case '"': dst[out++] = '"'; src++; break;
        case '0': case '1': case '2': case '3':
        case '4': case '5': case '6': case '7': {
            int val = 0;
            int digits = 0;
            while (digits < 3 && *src >= '0' && *src <= '7') {
                val = val * 8 + (*src++ - '0');
                digits++;
            }
            dst[out++] = (char)val;
            break;
        }
        case '\0':
            dst[out++] = '\\';
            break;
        default:
            dst[out++] = *src++;
            break;
        }
    }
    dst[out] = '\0';
    return out;
}

static int builtin_printf(int argc, char **argv)
{
    char fmtbuf[1024];
    size_t flen;
    int argi = 2;

    if (argc < 2) {
        return 1;
    }
    flen = unescape_fmt(argv[1], fmtbuf, sizeof(fmtbuf));
    for (;;) {
        size_t p = 0;
        int used_arg = 0;
        while (p < flen) {
            if (fmtbuf[p] != '%') {
                v7_write(1, &fmtbuf[p], 1);
                p++;
                continue;
            }
            if (p + 1 < flen && fmtbuf[p + 1] == '%') {
                v7_write(1, "%", 1);
                p += 2;
                continue;
            }
            {
                char spec[32];
                size_t sn = 0;
                char conv;
                const char *val;
                spec[sn++] = '%';
                p++;
                while (p < flen && strchr("-+ #0", fmtbuf[p]) != NULL && sn + 2 < sizeof(spec)) {
                    spec[sn++] = fmtbuf[p++];
                }
                while (p < flen && fmtbuf[p] >= '0' && fmtbuf[p] <= '9' && sn + 2 < sizeof(spec)) {
                    spec[sn++] = fmtbuf[p++];
                }
                if (p < flen && fmtbuf[p] == '.' && sn + 2 < sizeof(spec)) {
                    spec[sn++] = fmtbuf[p++];
                    while (p < flen && fmtbuf[p] >= '0' && fmtbuf[p] <= '9' && sn + 2 < sizeof(spec)) {
                        spec[sn++] = fmtbuf[p++];
                    }
                }
                if (p < flen && (fmtbuf[p] == 'l' || fmtbuf[p] == 'h')) {
                    p++;
                }
                if (p >= flen) {
                    break;
                }
                conv = fmtbuf[p++];
                spec[sn++] = conv;
                spec[sn] = '\0';
                val = argi < argc ? argv[argi++] : NULL;
                if (val != NULL) {
                    used_arg = 1;
                }
                if (conv == 's') {
                    char out[2048];
                    int n = snprintf(out, sizeof(out), spec, val != NULL ? val : "");
                    if (n > 0) {
                        size_t l = (size_t)n < sizeof(out) ? (size_t)n : sizeof(out) - 1;
                        v7_write(1, out, l);
                    }
                } else if (conv == 'c') {
                    char ch = (val != NULL && val[0] != '\0') ? val[0] : 0;
                    v7_write(1, &ch, 1);
                } else if (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'o' ||
                           conv == 'x' || conv == 'X') {
                    char out[128];
                    long num = 0;
                    int n;
                    if (val != NULL) {
                        parse_long_dec(val, &num);
                    }
                    n = snprintf(out, sizeof(out), spec, (int)num);
                    if (n > 0) {
                        size_t l = (size_t)n < sizeof(out) ? (size_t)n : sizeof(out) - 1;
                        v7_write(1, out, l);
                    }
                } else {
                    char c = conv;
                    v7_write(1, &c, 1);
                }
            }
        }
        if (!used_arg || argi >= argc) {
            break;
        }
    }
    return 0;
}

static int stat_mode_can(struct v7_stat *st, int bit)
{
    int uid = v7_getuid();
    int gid = v7_getgid();
    if (uid == 0) {
        return 1;
    }
    if (uid == st->st_uid) {
        return ((st->st_mode >> 6) & bit) != 0;
    }
    if (gid == st->st_gid) {
        return ((st->st_mode >> 3) & bit) != 0;
    }
    return (st->st_mode & bit) != 0;
}

static int test_unary(const char *op, const char *arg)
{
    struct v7_stat st;
    int ok;

    if (strcmp(op, "-z") == 0) return arg[0] == '\0';
    if (strcmp(op, "-n") == 0) return arg[0] != '\0';
    if (strcmp(op, "-t") == 0) {
        long fd = 0;
        parse_long_dec(arg, &fd);
        return v7_fstat((int)fd, &st) == 0 && (st.st_mode & V7_S_IFMT) == V7_S_IFCHR;
    }
    ok = (v7_stat(arg, &st) == 0);
    if (strcmp(op, "-e") == 0 || strcmp(op, "-a") == 0) return ok;
    if (!ok) return 0;
    if (strcmp(op, "-f") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFREG;
    if (strcmp(op, "-d") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFDIR;
    if (strcmp(op, "-s") == 0) return st.st_size > 0;
    if (strcmp(op, "-c") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFCHR;
    if (strcmp(op, "-b") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFBLK;
    if (strcmp(op, "-p") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFIFO;
    if (strcmp(op, "-L") == 0 || strcmp(op, "-h") == 0) return (st.st_mode & V7_S_IFMT) == V7_S_IFLNK;
    if (strcmp(op, "-r") == 0) return stat_mode_can(&st, 4);
    if (strcmp(op, "-w") == 0) return stat_mode_can(&st, 2);
    if (strcmp(op, "-x") == 0) {
        if (v7_getuid() == 0) {
            return (st.st_mode & 0111) != 0;
        }
        return stat_mode_can(&st, 1);
    }
    return 0;
}

typedef struct TestCtx {
    char **args;
    int argc;
    int pos;
} TestCtx;

static int test_or(TestCtx *t);

static int test_primary(TestCtx *t)
{
    if (t->pos >= t->argc) {
        return 0;
    }
    if (strcmp(t->args[t->pos], "!") == 0) {
        t->pos++;
        return !test_primary(t);
    }
    if (strcmp(t->args[t->pos], "(") == 0) {
        int v;
        t->pos++;
        v = test_or(t);
        if (t->pos < t->argc && strcmp(t->args[t->pos], ")") == 0) {
            t->pos++;
        }
        return v;
    }
    if (t->pos + 1 < t->argc && t->args[t->pos][0] == '-' &&
        t->args[t->pos][1] != '\0' &&
        (strcmp(t->args[t->pos], "-z") == 0 || strcmp(t->args[t->pos], "-n") == 0 ||
         strcmp(t->args[t->pos], "-e") == 0 || strcmp(t->args[t->pos], "-f") == 0 ||
         strcmp(t->args[t->pos], "-d") == 0 || strcmp(t->args[t->pos], "-s") == 0 ||
         strcmp(t->args[t->pos], "-r") == 0 || strcmp(t->args[t->pos], "-w") == 0 ||
         strcmp(t->args[t->pos], "-x") == 0 || strcmp(t->args[t->pos], "-c") == 0 ||
         strcmp(t->args[t->pos], "-b") == 0 || strcmp(t->args[t->pos], "-p") == 0 ||
         strcmp(t->args[t->pos], "-L") == 0 || strcmp(t->args[t->pos], "-h") == 0 ||
         strcmp(t->args[t->pos], "-t") == 0)) {
        const char *op = t->args[t->pos];
        const char *arg = t->args[t->pos + 1];
        t->pos += 2;
        return test_unary(op, arg);
    }
    if (t->pos + 2 < t->argc) {
        const char *a = t->args[t->pos];
        const char *op = t->args[t->pos + 1];
        const char *b = t->args[t->pos + 2];
        long la = 0;
        long lb = 0;
        if (strcmp(op, "=") == 0 || strcmp(op, "==") == 0) {
            t->pos += 3;
            return strcmp(a, b) == 0;
        }
        if (strcmp(op, "!=") == 0) {
            t->pos += 3;
            return strcmp(a, b) != 0;
        }
        if (strcmp(op, "-eq") == 0 || strcmp(op, "-ne") == 0 ||
            strcmp(op, "-lt") == 0 || strcmp(op, "-le") == 0 ||
            strcmp(op, "-gt") == 0 || strcmp(op, "-ge") == 0) {
            if (!parse_long_dec(a, &la) || !parse_long_dec(b, &lb)) {
                t->pos += 3;
                return 0;
            }
            t->pos += 3;
            if (strcmp(op, "-eq") == 0) return la == lb;
            if (strcmp(op, "-ne") == 0) return la != lb;
            if (strcmp(op, "-lt") == 0) return la < lb;
            if (strcmp(op, "-le") == 0) return la <= lb;
            if (strcmp(op, "-gt") == 0) return la > lb;
            return la >= lb;
        }
    }
    {
        int v = t->args[t->pos][0] != '\0';
        t->pos++;
        return v;
    }
}

static int test_and(TestCtx *t)
{
    int v = test_primary(t);
    while (t->pos < t->argc && strcmp(t->args[t->pos], "-a") == 0) {
        int r;
        t->pos++;
        r = test_primary(t);
        v = v && r;
    }
    return v;
}

static int test_or(TestCtx *t)
{
    int v = test_and(t);
    while (t->pos < t->argc && strcmp(t->args[t->pos], "-o") == 0) {
        int r;
        t->pos++;
        r = test_and(t);
        v = v || r;
    }
    return v;
}

static int builtin_test(int argc, char **argv)
{
    TestCtx t;
    if (strcmp(argv[0], "[") == 0) {
        if (argc < 2 || strcmp(argv[argc - 1], "]") != 0) {
            err_printf("sh: [: missing ]\n");
            return 2;
        }
        argc--;
    }
    if (argc <= 1) {
        return 1;
    }
    t.args = argv;
    t.argc = argc;
    t.pos = 1;
    if (argc == 2) {
        return argv[1][0] != '\0' ? 0 : 1;
    }
    return test_or(&t) ? 0 : 1;
}

static int shell_read_fd(int fd, Buf *line, int raw)
{
    int got = 0;
    buf_init(line);
    for (;;) {
        char c;
        int n = v7_read(fd, &c, 1);
        if (n <= 0) {
            break;
        }
        got = 1;
        if (c == '\\' && !raw) {
            char nx;
            int n2 = v7_read(fd, &nx, 1);
            if (n2 <= 0) {
                buf_putc(line, '\\');
                break;
            }
            if (nx == '\n') {
                continue;
            }
            buf_putc(line, nx);
            continue;
        }
        if (c == '\n') {
            break;
        }
        buf_putc(line, c);
    }
    if (!got && line->len == 0) {
        return 1;
    }
    return 0;
}

static int builtin_read(int argc, char **argv)
{
    Buf line;
    char *s;
    const char *ifs;
    int start = 1;
    int nvars;
    int i;
    int raw = 0;

    while (start < argc && argv[start][0] == '-') {
        if (strcmp(argv[start], "--") == 0) {
            start++;
            break;
        }
        if (strcmp(argv[start], "-r") == 0) {
            raw = 1;
            start++;
            continue;
        }
        if (argv[start][1] == '\0') {
            start++;
            continue;
        }
        break;
    }
    if (shell_read_fd(0, &line, raw) != 0) {
        free(line.data);
        return 1;
    }
    s = buf_take(&line);
    ifs = var_get("IFS");
    if (ifs == NULL) {
        ifs = " \t\n";
    }
    if (start >= argc) {
        /* default REPLY */
        char *p = s;
        size_t len;
        while (*p != '\0' && strchr(ifs, *p) != NULL) p++;
        len = strlen(p);
        while (len > 0 && strchr(ifs, p[len - 1]) != NULL) len--;
        {
            char *val = xstrndup(p, len);
            var_set_keep_export("REPLY", val);
            free(val);
        }
        free(s);
        return 0;
    }
    nvars = argc - start;
    if (nvars == 1) {
        char *p = s;
        size_t len;
        while (*p != '\0' && strchr(ifs, *p) != NULL) p++;
        len = strlen(p);
        while (len > 0 && strchr(ifs, p[len - 1]) != NULL) len--;
        {
            char *val = xstrndup(p, len);
            var_set_keep_export(argv[start], val);
            free(val);
        }
        free(s);
        return 0;
    }
    {
        char *p = s;
        for (i = 0; i < nvars; i++) {
            char *startp;
            char *endp;
            char *val;
            while (*p != '\0' && strchr(ifs, *p) != NULL) p++;
            startp = p;
            if (i == nvars - 1) {
                endp = p + strlen(p);
                while (endp > startp && strchr(ifs, endp[-1]) != NULL) endp--;
            } else {
                while (*p != '\0' && strchr(ifs, *p) == NULL) p++;
                endp = p;
            }
            val = xstrndup(startp, (size_t)(endp - startp));
            var_set_keep_export(argv[start + i], val);
            free(val);
        }
    }
    free(s);
    return 0;
}

static void normalize_path(const char *base, const char *path, char *out, size_t cap)
{
    Buf combined;
    Buf result;
    char *parts[128];
    int nparts = 0;
    const char *p;
    size_t i;

    buf_init(&combined);
    if (path[0] == '/') {
        buf_puts(&combined, path);
    } else {
        const char *b = base != NULL ? base : "/";
        buf_puts(&combined, b);
        if (combined.len == 0 || combined.data[combined.len - 1] != '/') {
            buf_putc(&combined, '/');
        }
        buf_puts(&combined, path);
    }
    p = combined.data != NULL ? combined.data : "/";
    while (*p != '\0') {
        while (*p == '/') p++;
        if (*p == '\0') break;
        {
            const char *start = p;
            while (*p != '\0' && *p != '/') p++;
            {
                size_t len = (size_t)(p - start);
                if (len == 1 && start[0] == '.') {
                    continue;
                }
                if (len == 2 && start[0] == '.' && start[1] == '.') {
                    if (nparts > 0) nparts--;
                    continue;
                }
                if (nparts < 128) {
                    parts[nparts++] = xstrndup(start, len);
                }
            }
        }
    }
    buf_init(&result);
    if (nparts == 0) {
        buf_putc(&result, '/');
    }
    for (i = 0; i < (size_t)nparts; i++) {
        buf_putc(&result, '/');
        buf_puts(&result, parts[i]);
        free(parts[i]);
    }
    {
        size_t len = result.len < cap - 1 ? result.len : cap - 1;
        memcpy(out, result.data != NULL ? result.data : "/", len);
        out[len] = '\0';
    }
    free(result.data);
    free(combined.data);
}

static int builtin_cd(int argc, char **argv)
{
    const char *target;
    const char *oldpwd = var_get("PWD");
    char newpwd[1024];
    char oldbuf[1024];

    if (argc < 2) {
        target = var_get("HOME");
        if (target == NULL) {
            err_printf("sh: cd: HOME not set\n");
            return 1;
        }
    } else if (strcmp(argv[1], "-") == 0) {
        target = var_get("OLDPWD");
        if (target == NULL) {
            err_printf("sh: cd: OLDPWD not set\n");
            return 1;
        }
        print_out_str(target);
        print_out_str("\n");
    } else {
        target = argv[1];
    }
    if (oldpwd != NULL) {
        size_t len = strlen(oldpwd) < sizeof(oldbuf) - 1 ? strlen(oldpwd) : sizeof(oldbuf) - 1;
        memcpy(oldbuf, oldpwd, len);
        oldbuf[len] = '\0';
    } else {
        oldbuf[0] = '\0';
    }
    if (v7_chdir(target) != 0) {
        err_printf("sh: cd: %s: no such directory\n", target);
        return 1;
    }
    normalize_path(oldbuf[0] != '\0' ? oldbuf : "/", target, newpwd, sizeof(newpwd));
    var_set_keep_export("OLDPWD", oldbuf);
    var_set_keep_export("PWD", newpwd);
    return 0;
}

static int builtin_pwd(int argc, char **argv)
{
    const char *p = var_get("PWD");
    (void)argc;
    (void)argv;
    if (p == NULL || *p == '\0') {
        p = "/";
    }
    print_out_str(p);
    print_out_str("\n");
    return 0;
}

static int builtin_export(int argc, char **argv)
{
    int i;
    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-p") == 0) {
            Var *v;
            for (v = g_vars; v != NULL; v = v->next) {
                if (v->exported) {
                    print_out_str("export ");
                    print_out_str(v->name);
                    print_out_str("=");
                    print_out_str(v->value);
                    print_out_str("\n");
                }
            }
            continue;
        }
        {
            const char *eq = strchr(arg, '=');
            if (eq != NULL) {
                char *name = xstrndup(arg, (size_t)(eq - arg));
                var_set_keep_export(name, eq + 1);
                var_set_exported_flag(name, 1);
                free(name);
            } else {
                var_set_exported_flag(arg, 1);
            }
        }
    }
    return 0;
}

static int builtin_unset(int argc, char **argv)
{
    int i = 1;
    int funcs = 0;
    int status = 0;
    if (i < argc && strcmp(argv[i], "-f") == 0) {
        funcs = 1;
        i++;
    }
    for (; i < argc; i++) {
        if (funcs) {
            func_remove(argv[i]);
        } else {
            if (var_is_readonly(argv[i])) {
                err_printf("sh: unset: %s: is read only\n", argv[i]);
                status = 1;
            } else {
                var_unset(argv[i]);
            }
        }
    }
    return status;
}

static int builtin_umask(int argc, char **argv)
{
    int old;
    if (argc < 2) {
        old = (int)v7_umask(0);
        v7_umask(old);
        printf("0%03o\n", old);
        return 0;
    }
    {
        const char *s = argv[1];
        int val = 0;
        if (*s == '0' && s[1] != '\0' && s[1] >= '0' && s[1] <= '7') {
            s++;
        }
        while (*s != '\0') {
            if (*s < '0' || *s > '7') {
                err_printf("sh: umask: invalid mask\n");
                return 1;
            }
            val = val * 8 + (*s - '0');
            s++;
        }
        v7_umask(val);
    }
    return 0;
}

static int builtin_exit(int argc, char **argv)
{
    long code = last_status;
    if (argc > 1) {
        if (!parse_long_dec(argv[1], &code)) {
            code = last_status;
        }
    }
    shell_exit((int)code);
    return 0;
}

static int builtin_shift(int argc, char **argv)
{
    long n = 1;
    int i;
    if (argc > 1) {
        if (!parse_long_dec(argv[1], &n) || n < 0) {
            return 1;
        }
    }
    if (n > pos_count) {
        return 1;
    }
    for (i = 0; i < pos_count - (int)n; i++) {
        pos_params[i] = pos_params[i + (int)n];
    }
    pos_count -= (int)n;
    return 0;
}

static void set_positional(char **args, int n)
{
    int i;
    pos_params = n > 0 ? (char **)xmalloc((size_t)n * sizeof(char *)) : NULL;
    pos_count = n;
    for (i = 0; i < n; i++) {
        pos_params[i] = xstrdup(args[i]);
    }
}

static int builtin_set(int argc, char **argv)
{
    int i = 1;
    if (argc == 1) {
        Var *v;
        for (v = g_vars; v != NULL; v = v->next) {
            print_out_str(v->name);
            print_out_str("=");
            print_out_str(v->value);
            print_out_str("\n");
        }
        return 0;
    }
    while (i < argc) {
        const char *arg = argv[i];
        if (strcmp(arg, "--") == 0) {
            set_positional(argv + i + 1, argc - i - 1);
            return 0;
        }
        if (strcmp(arg, "-") == 0) {
            i++;
            continue;
        }
        if (arg[0] == '-' || arg[0] == '+') {
            int on = (arg[0] == '-');
            const char *p = arg + 1;
            if (*p == '\0') {
                i++;
                continue;
            }
            if (strcmp(p, "o") == 0 && i + 1 < argc) {
                const char *opt = argv[++i];
                if (strcmp(opt, "errexit") == 0) opt_errexit = on;
                else if (strcmp(opt, "noclobber") == 0) opt_noclobber = on;
                else if (strcmp(opt, "nounset") == 0) opt_nounset = on;
                else if (strcmp(opt, "xtrace") == 0) opt_trace = on;
                i++;
                continue;
            }
            while (*p != '\0') {
                if (*p == 'e') opt_errexit = on;
                else if (*p == 'C') opt_noclobber = on;
                else if (*p == 'u') opt_nounset = on;
                else if (*p == 'x') opt_trace = on;
                p++;
            }
            i++;
            continue;
        }
        set_positional(argv + i, argc - i);
        return 0;
    }
    return 0;
}

static int builtin_break_continue(int is_break, int argc, char **argv)
{
    long n = 1;
    if (argc > 1) {
        if (!parse_long_dec(argv[1], &n) || n < 1) {
            return 1;
        }
    }
    if (is_break) {
        break_count = (int)n;
    } else {
        continue_count = (int)n;
    }
    return 0;
}

static int builtin_return(int argc, char **argv)
{
    long n = last_status;
    if (argc > 1) {
        if (!parse_long_dec(argv[1], &n)) {
            n = last_status;
        }
    }
    return_flag = 1;
    return_status = (int)n;
    return 0;
}

static void trap_set(int sig, const char *action)
{
    if (sig < 0 || sig >= 32) {
        return;
    }
    if (traps[sig] != NULL) {
        free(traps[sig]);
        traps[sig] = NULL;
    }
    if (action != NULL && strcmp(action, "-") != 0) {
        traps[sig] = xstrdup(action);
        if (sig > 0) {
            if (action[0] == '\0') {
                trap_installed_mask &= ~(1u << sig);
                v7_signal(sig, 1);
            } else {
                trap_installed_mask |= (1u << sig);
                v7_signal(sig, (int)(size_t)&shell_signal_handler);
            }
        }
    } else if (sig > 0) {
        trap_installed_mask &= ~(1u << sig);
        v7_signal(sig, 0);
    }
}

static int signal_name_to_num(const char *s)
{
    if (strcmp(s, "0") == 0 || strcmp(s, "EXIT") == 0) return 0;
    if (strcmp(s, "HUP") == 0) return 1;
    if (strcmp(s, "INT") == 0) return 2;
    if (strcmp(s, "QUIT") == 0) return 3;
    if (strcmp(s, "ILL") == 0) return 4;
    if (strcmp(s, "TRAP") == 0) return 5;
    if (strcmp(s, "ABRT") == 0) return 6;
    if (strcmp(s, "FPE") == 0) return 8;
    if (strcmp(s, "KILL") == 0) return 9;
    if (strcmp(s, "SEGV") == 0) return 11;
    if (strcmp(s, "PIPE") == 0) return 13;
    if (strcmp(s, "ALRM") == 0) return 14;
    if (strcmp(s, "TERM") == 0) return 15;
    if (s[0] >= '0' && s[0] <= '9') return atoi(s);
    return -1;
}

static int builtin_trap(int argc, char **argv)
{
    int i;
    if (argc == 1) {
        for (i = 0; i < 32; i++) {
            if (traps[i] != NULL) {
                printf("%d: %s\n", i, traps[i]);
            }
        }
        return 0;
    }
    if (argc == 2) {
        /* one argument: reset listed signal (or print) */
        int sig = signal_name_to_num(argv[1]);
        if (sig >= 0) {
            trap_set(sig, "-");
            return 0;
        }
    }
    {
        const char *action = argv[1];
        for (i = 2; i < argc; i++) {
            int sig = signal_name_to_num(argv[i]);
            if (sig >= 0) {
                trap_set(sig, action);
            }
        }
    }
    return 0;
}

static int find_in_path(const char *cmd, char *out, size_t cap)
{
    const char *path = var_get("PATH");
    const char *p;
    struct v7_stat st;
    if (strchr(cmd, '/') != NULL) {
        if (v7_stat(cmd, &st) == 0) {
            size_t len = strlen(cmd) < cap - 1 ? strlen(cmd) : cap - 1;
            memcpy(out, cmd, len);
            out[len] = '\0';
            return 0;
        }
        return -1;
    }
    if (path == NULL || *path == '\0') {
        path = "/usr/bin:/bin";
    }
    p = path;
    while (*p != '\0') {
        const char *colon = strchr(p, ':');
        size_t plen = colon != NULL ? (size_t)(colon - p) : strlen(p);
        Buf cand;
        buf_init(&cand);
        if (plen > 0) {
            buf_putn(&cand, p, plen);
            buf_putc(&cand, '/');
        }
        buf_puts(&cand, cmd);
        if (v7_stat(cand.data, &st) == 0 && (st.st_mode & V7_S_IFMT) == V7_S_IFREG) {
            size_t len = cand.len < cap - 1 ? cand.len : cap - 1;
            memcpy(out, cand.data, len);
            out[len] = '\0';
            free(cand.data);
            return 0;
        }
        free(cand.data);
        if (colon == NULL) {
            break;
        }
        p = colon + 1;
    }
    return -1;
}

static int builtin_command(int argc, char **argv)
{
    if (argc >= 2 && (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "-V") == 0)) {
        int i;
        int status = 0;
        for (i = 2; i < argc; i++) {
            char path[512];
            if (is_builtin_name(argv[i])) {
                print_out_str(argv[i]);
                print_out_str("\n");
            } else if (func_find(argv[i]) != NULL) {
                print_out_str(argv[i]);
                print_out_str("\n");
            } else if (find_in_path(argv[i], path, sizeof(path)) == 0) {
                print_out_str(path);
                print_out_str("\n");
            } else {
                status = 1;
            }
        }
        return status;
    }
    if (argc >= 2) {
        /* execute the remaining command in a child */
        int pid = v7_fork();
        if (pid == 0) {
            char **envp = build_envp(NULL, 0);
            exec_external(argv + 1, envp);
            err_printf("sh: %s: not found\n", argv[1]);
            v7_exit(127);
        }
        if (pid < 0) {
            return 1;
        }
        return wait_for_pid(pid);
    }
    return 0;
}

static int builtin_eval(int argc, char **argv)
{
    Buf b;
    int i;
    int st;
    buf_init(&b);
    for (i = 1; i < argc; i++) {
        if (i > 1) buf_putc(&b, ' ');
        buf_puts(&b, argv[i]);
    }
    {
        char *text = buf_take(&b);
        st = eval_in_current(text, strlen(text));
        free(text);
    }
    return st;
}

static int builtin_source(int argc, char **argv)
{
    char path[512];
    int fd;
    Buf content;
    char tmp[512];
    int n;
    int st;

    if (argc < 2) {
        err_printf("sh: .: filename argument required\n");
        return 2;
    }
    if (find_in_path(argv[1], path, sizeof(path)) != 0) {
        if (argv[1][0] == '/' || strchr(argv[1], '/') != NULL) {
            err_printf("sh: .: %s: not found\n", argv[1]);
        } else {
            err_printf("sh: .: %s: not found\n", argv[1]);
        }
        return 1;
    }
    fd = v7_open(path, V7_O_RDONLY);
    if (fd < 0) {
        err_printf("sh: .: %s: cannot open\n", path);
        return 1;
    }
    buf_init(&content);
    while ((n = v7_read(fd, tmp, sizeof(tmp))) > 0) {
        buf_putn(&content, tmp, (size_t)n);
    }
    v7_close(fd);
    {
        char *text = buf_take(&content);
        st = eval_in_current(text, strlen(text));
        free(text);
        if (return_flag && func_depth == 0) {
            return_flag = 0;
            st = return_status;
        }
    }
    return st;
}

static int builtin_wait(int argc, char **argv)
{
    int st = 0;
    int status = 0;
    if (argc > 1) {
        long pid;
        parse_long_dec(argv[1], &pid);
        return wait_for_pid((int)pid);
    }
    for (;;) {
        int w = v7_wait(&st);
        if (w < 0) {
            break;
        }
        status = convert_wait_status(st);
    }
    return status;
}

static int builtin_exec(int argc, char **argv)
{
    if (argc < 2) {
        return 0;
    }
    {
        char **envp = build_envp(NULL, 0);
        exec_external(argv + 1, envp);
        err_printf("sh: exec: %s: not found\n", argv[1]);
        return 127;
    }
}

static int builtin_kill(int argc, char **argv)
{
    int sig = 15;
    int i = 1;
    if (i < argc && argv[i][0] == '-') {
        sig = signal_name_to_num(argv[i] + 1);
        if (sig < 0) sig = 15;
        i++;
    }
    for (; i < argc; i++) {
        long pid = 0;
        parse_long_dec(argv[i], &pid);
        if (v7_kill((int)pid, sig) != 0) {
            return 1;
        }
    }
    return 0;
}

typedef struct LocalSave {
    char *name;
    char *value;
    int existed;
    int exported;
    int readonly;
    struct LocalSave *next;
} LocalSave;

static LocalSave *local_saves = NULL;
static LocalSave *local_marks[64];
static int local_mark_sp = 0;

static int local_already_saved(const char *name)
{
    LocalSave *stop = local_mark_sp > 0 ? local_marks[local_mark_sp - 1] : NULL;
    LocalSave *s = local_saves;
    while (s != stop) {
        if (strcmp(s->name, name) == 0)
            return 1;
        s = s->next;
    }
    return 0;
}

static void local_save_var(const char *name)
{
    LocalSave *s;
    Var *v;
    if (local_already_saved(name))
        return;
    v = var_find(name);
    s = (LocalSave *)xmalloc(sizeof(LocalSave));
    s->name = xstrdup(name);
    if (v != NULL) {
        s->existed = 1;
        s->value = xstrdup(v->value != NULL ? v->value : "");
        s->exported = v->exported;
        s->readonly = v->readonly;
    } else {
        s->existed = 0;
        s->value = NULL;
        s->exported = 0;
        s->readonly = 0;
    }
    s->next = local_saves;
    local_saves = s;
}

static void local_push_frame(void)
{
    if (local_mark_sp < 64)
        local_marks[local_mark_sp] = local_saves;
    local_mark_sp++;
}

static void local_pop_frame(void)
{
    LocalSave *mark;
    if (local_mark_sp <= 0)
        return;
    local_mark_sp--;
    mark = local_mark_sp < 64 ? local_marks[local_mark_sp] : NULL;
    while (local_saves != mark) {
        LocalSave *s = local_saves;
        local_saves = s->next;
        if (s->existed) {
            Var *v = var_find(s->name);
            if (v == NULL) {
                var_set_keep_export(s->name, s->value != NULL ? s->value : "");
                v = var_find(s->name);
            } else {
                free(v->value);
                v->value = xstrdup(s->value != NULL ? s->value : "");
            }
            if (v != NULL) {
                v->exported = s->exported;
                v->readonly = s->readonly;
            }
        } else {
            var_unset(s->name);
        }
        free(s->name);
        free(s->value);
        free(s);
    }
}

static int builtin_local(int argc, char **argv)
{
    int i;
    for (i = 1; i < argc; i++) {
        const char *eq = strchr(argv[i], '=');
        if (eq != NULL) {
            char *name = xstrndup(argv[i], (size_t)(eq - argv[i]));
            local_save_var(name);
            var_set_keep_export(name, eq + 1);
            free(name);
        } else {
            local_save_var(argv[i]);
            var_set_keep_export(argv[i], "");
        }
    }
    return 0;
}

static int builtin_readonly(int argc, char **argv)
{
    int i;
    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *eq;
        if (arg[0] == '-') {
            continue;
        }
        eq = strchr(arg, '=');
        if (eq != NULL) {
            char *name = xstrndup(arg, (size_t)(eq - arg));
            var_set_keep_export(name, eq + 1);
            Var *v = var_find(name);
            if (v != NULL) v->readonly = 1;
            free(name);
        } else {
            Var *v = var_find(arg);
            if (v == NULL) {
                var_set_keep_export(arg, "");
                v = var_find(arg);
            }
            if (v != NULL) v->readonly = 1;
        }
    }
    return 0;
}

static int builtin_getopts(int argc, char **argv)
{
    const char *optstr;
    const char *name;
    char **args;
    int nargs;
    const char *ind_s;
    long ind = 1;
    int silent = 0;
    int pos;
    const char *arg;
    char optch;
    const char *spec;
    char value[2];

    if (argc < 3) {
        return 2;
    }
    optstr = argv[1];
    name = argv[2];
    if (argc > 3) {
        args = argv + 3;
        nargs = argc - 3;
    } else {
        args = pos_params;
        nargs = pos_count;
    }
    ind_s = var_get("OPTIND");
    if (ind_s != NULL) {
        if (!parse_long_dec(ind_s, &ind) || ind < 1)
            ind = 1;
    }
    if (ind != getopts_last_ind) {
        getopts_offset = 0;
        getopts_last_ind = (int)ind;
    }
    if (optstr[0] == ':') {
        silent = 1;
        optstr++;
    }
    if (ind - 1 >= nargs) {
        var_set_keep_export(name, "?");
        return 1;
    }
    arg = args[ind - 1];
    if (getopts_offset == 0) {
        if (arg[0] != '-' || arg[1] == '\0') {
            var_set_keep_export(name, "?");
            return 1;
        }
        if (strcmp(arg, "--") == 0) {
            char b[16];
            snprintf(b, sizeof(b), "%ld", ind + 1);
            var_set_keep_export("OPTIND", b);
            var_set_keep_export(name, "?");
            return 1;
        }
        getopts_offset = 1;
    }
    optch = arg[getopts_offset++];
    pos = getopts_offset;
    if (arg[pos] == '\0') {
        long next = ind + 1;
        char b[16];
        snprintf(b, sizeof(b), "%ld", next);
        var_set_keep_export("OPTIND", b);
        getopts_offset = 0;
        getopts_last_ind = (int)next;
    }
    value[0] = optch;
    value[1] = '\0';
    spec = strchr(optstr, optch);
    if (spec == NULL || optch == ':') {
        var_set_keep_export(name, "?");
        var_unset("OPTARG");
        return 0;
    }
    if (spec[1] == ':') {
        const char *rest = arg + pos;
        var_set_keep_export(name, value);
        if (*rest != '\0') {
            long next = ind + 1;
            char b[16];
            var_set_keep_export("OPTARG", rest);
            snprintf(b, sizeof(b), "%ld", next);
            var_set_keep_export("OPTIND", b);
            getopts_offset = 0;
            getopts_last_ind = (int)next;
        } else if (ind < nargs) {
            long next = ind + 2;
            char b[16];
            var_set_keep_export("OPTARG", args[ind]);
            snprintf(b, sizeof(b), "%ld", next);
            var_set_keep_export("OPTIND", b);
            getopts_offset = 0;
            getopts_last_ind = (int)next;
        } else {
            var_unset("OPTARG");
            if (silent) {
                var_set_keep_export(name, ":");
                var_set_keep_export("OPTARG", value);
            } else {
                var_set_keep_export(name, "?");
                err_printf("sh: getopts: option requires an argument -- %c\n", optch);
            }
        }
    } else {
        var_unset("OPTARG");
        var_set_keep_export(name, value);
    }
    return 0;
}

static int run_builtin(int argc, char **argv)
{
    const char *name = argv[0];
    if (strcmp(name, ":") == 0) return 0;
    if (strcmp(name, "true") == 0) return 0;
    if (strcmp(name, "false") == 0) return 1;
    if (strcmp(name, "echo") == 0) return builtin_echo(argc, argv);
    if (strcmp(name, "printf") == 0) return builtin_printf(argc, argv);
    if (strcmp(name, "test") == 0 || strcmp(name, "[") == 0) return builtin_test(argc, argv);
    if (strcmp(name, "read") == 0) return builtin_read(argc, argv);
    if (strcmp(name, "cd") == 0) return builtin_cd(argc, argv);
    if (strcmp(name, "pwd") == 0) return builtin_pwd(argc, argv);
    if (strcmp(name, "export") == 0) return builtin_export(argc, argv);
    if (strcmp(name, "unset") == 0) return builtin_unset(argc, argv);
    if (strcmp(name, "umask") == 0) return builtin_umask(argc, argv);
    if (strcmp(name, "exit") == 0) return builtin_exit(argc, argv);
    if (strcmp(name, "shift") == 0) return builtin_shift(argc, argv);
    if (strcmp(name, "set") == 0) return builtin_set(argc, argv);
    if (strcmp(name, "break") == 0) return builtin_break_continue(1, argc, argv);
    if (strcmp(name, "continue") == 0) return builtin_break_continue(0, argc, argv);
    if (strcmp(name, "return") == 0) return builtin_return(argc, argv);
    if (strcmp(name, "trap") == 0) return builtin_trap(argc, argv);
    if (strcmp(name, "command") == 0) return builtin_command(argc, argv);
    if (strcmp(name, "type") == 0) {
        char *na[3];
        na[0] = (char *)"command";
        na[1] = (char *)"-v";
        na[2] = NULL;
        (void)na;
        return builtin_command(argc, argv);
    }
    if (strcmp(name, "eval") == 0) return builtin_eval(argc, argv);
    if (strcmp(name, ".") == 0 || strcmp(name, "source") == 0) return builtin_source(argc, argv);
    if (strcmp(name, "wait") == 0) return builtin_wait(argc, argv);
    if (strcmp(name, "exec") == 0) return builtin_exec(argc, argv);
    if (strcmp(name, "kill") == 0) return builtin_kill(argc, argv);
    if (strcmp(name, "local") == 0) return builtin_local(argc, argv);
    if (strcmp(name, "readonly") == 0) return builtin_readonly(argc, argv);
    if (strcmp(name, "getopts") == 0) return builtin_getopts(argc, argv);
    return 0;
}

/* ------------------------------------------------------------------ */
/* executor                                                            */
/* ------------------------------------------------------------------ */

static int call_function(Func *f, char **fargs, int nfargs, int ignore_e)
{
    char **saved_params = pos_params;
    int saved_count = pos_count;
    int saved_return_flag = return_flag;
    int saved_return_status = return_status;
    int st;

    set_positional(fargs, nfargs);
    return_flag = 0;
    return_status = 0;
    func_depth++;
    local_push_frame();
    st = exec_node(f->body, ignore_e);
    if (return_flag) {
        st = return_status;
    }
    local_pop_frame();
    func_depth--;
    return_flag = saved_return_flag;
    return_status = saved_return_status;
    pos_params = saved_params;
    pos_count = saved_count;
    return st;
}

static int exec_simple(SimpleCmd *sc, int ignore_e)
{
    AssignVal *assigns = NULL;
    int nassigns = 0;
    int first_cmd = 0;
    int i;
    StrVec argv;
    char **args;
    int status = 0;
    int is_builtin;
    Func *fn;

    sv_init(&argv);
    while (first_cmd < sc->nwords && word_is_assignment(sc->words[first_cmd])) {
        const char *w = sc->words[first_cmd];
        const char *eq = strchr(w, '=');
        AssignVal *na = (AssignVal *)xmalloc((size_t)(nassigns + 1) * sizeof(AssignVal));
        if (nassigns > 0) {
            memcpy(na, assigns, (size_t)nassigns * sizeof(AssignVal));
            free(assigns);
        }
        assigns = na;
        assigns[nassigns].name = xstrndup(w, (size_t)(eq - w));
        assigns[nassigns].value = expand_to_string(eq + 1);
        nassigns++;
        first_cmd++;
    }
    for (i = first_cmd; i < sc->nwords; i++) {
        expand_word_to_fields(sc->words[i], &argv);
    }
    if (argv.len == 0) {
        SavedFds save;
        save.n = 0;
        if (apply_redirs(sc->redirs, &save) != 0) {
            restore_fds(&save);
            status = 1;
        } else {
            status = 0;
            for (i = 0; i < nassigns; i++) {
                if (var_is_readonly(assigns[i].name)) {
                    err_printf("sh: %s: is read only\n", assigns[i].name);
                    status = 1;
                    break;
                }
                var_set_keep_export(assigns[i].name, assigns[i].value);
            }
            restore_fds(&save);
            /* assignment status is that of the last command substitution */
            if (status == 0)
                status = last_status;
        }
        return status;
    }
    args = (char **)xmalloc((size_t)(argv.len + 1) * sizeof(char *));
    for (i = 0; i < argv.len; i++) {
        args[i] = argv.items[i];
    }
    args[argv.len] = NULL;
    is_builtin = is_builtin_name(args[0]);
    fn = func_find(args[0]);

    if (fn != NULL && !is_builtin) {
        SavedFds save;
        char **old_vals = (char **)xmalloc((size_t)(nassigns + 1) * sizeof(char *));
        int *old_present = (int *)xmalloc((size_t)(nassigns + 1) * sizeof(int));
        int *old_exp = (int *)xmalloc((size_t)(nassigns + 1) * sizeof(int));
        save.n = 0;
        for (i = 0; i < nassigns; i++) {
            Var *v = var_find(assigns[i].name);
            old_present[i] = v != NULL;
            old_vals[i] = v != NULL ? xstrdup(v->value) : NULL;
            old_exp[i] = v != NULL ? v->exported : 0;
        }
        for (i = 0; i < nassigns; i++) {
            var_set_keep_export(assigns[i].name, assigns[i].value);
        }
        if (apply_redirs(sc->redirs, &save) != 0) {
            status = 1;
        } else {
            status = call_function(fn, args + 1, argv.len - 1, ignore_e);
        }
        restore_fds(&save);
        for (i = 0; i < nassigns; i++) {
            if (old_present[i]) {
                var_set_keep_export(assigns[i].name, old_vals[i]);
                var_set_exported_flag(assigns[i].name, old_exp[i]);
            } else {
                var_unset(assigns[i].name);
            }
            free(old_vals[i]);
        }
        free(old_vals);
        free(old_present);
        free(old_exp);
        return status;
    }
    if (is_builtin) {
        SavedFds save;
        char **old_vals = (char **)xmalloc((size_t)(nassigns + 1) * sizeof(char *));
        int *old_present = (int *)xmalloc((size_t)(nassigns + 1) * sizeof(int));
        int *old_exp = (int *)xmalloc((size_t)(nassigns + 1) * sizeof(int));
        save.n = 0;
        for (i = 0; i < nassigns; i++) {
            Var *v = var_find(assigns[i].name);
            old_present[i] = v != NULL;
            old_vals[i] = v != NULL ? xstrdup(v->value) : NULL;
            old_exp[i] = v != NULL ? v->exported : 0;
            var_set_keep_export(assigns[i].name, assigns[i].value);
        }
        if (apply_redirs(sc->redirs, &save) != 0) {
            status = 1;
        } else {
            status = run_builtin(argv.len, args);
        }
        restore_fds(&save);
        for (i = 0; i < nassigns; i++) {
            if (old_present[i]) {
                var_set_keep_export(assigns[i].name, old_vals[i]);
                var_set_exported_flag(assigns[i].name, old_exp[i]);
            } else {
                var_unset(assigns[i].name);
            }
            free(old_vals[i]);
        }
        free(old_vals);
        free(old_present);
        free(old_exp);
        return status;
    }
    {
        int pid;
        char **envp = build_envp(assigns, nassigns);
        pid = v7_fork();
        if (pid == 0) {
            if (apply_redirs(sc->redirs, NULL) != 0) {
                v7_exit(1);
            }
            exec_external(args, envp);
            err_printf("sh: %s: not found\n", args[0]);
            v7_exit(127);
        }
        if (pid < 0) {
            err_printf("sh: fork failed\n");
            free_envp(envp);
            return 1;
        }
        status = wait_for_pid(pid);
        free_envp(envp);
        return status;
    }
}

static int exec_list(Node *n, int ignore_e)
{
    ListItem *li;
    int status = 0;

    for (li = n->list; li != NULL; li = li->next) {
        if (li->async) {
            int pid = v7_fork();
            if (pid == 0) {
                int st = exec_node(li->node, 0);
                v7_exit(st & 0xff);
            }
            if (pid > 0) {
                last_bg_pid = pid;
            }
            status = 0;
        } else {
            status = exec_node(li->node, ignore_e);
        }
        last_status = status;
        if (break_count > 0 || continue_count > 0 || return_flag) {
            break;
        }
        if (opt_errexit && !ignore_e && no_errexit == 0 && status != 0) {
            shell_exit(status);
        }
    }
    return status;
}

static int exec_and_or(Node *n, int ignore_e)
{
    int st;
    no_errexit++;
    st = exec_node(n->left, 1);
    no_errexit--;
    if (n->kind == NK_AND) {
        if (st == 0) {
            st = exec_node(n->right, ignore_e);
        }
    } else {
        if (st != 0) {
            st = exec_node(n->right, ignore_e);
        }
    }
    last_status = st;
    return st;
}

static int exec_pipeline(Node *n, int ignore_e)
{
    int nst = n->nstages;
    int *pids;
    int *statuses;
    int prev_read = -1;
    int i;
    int status = 0;
    int remaining;

    if (nst == 1 && !n->negate) {
        return exec_node(n->stages[0], ignore_e);
    }
    pids = (int *)xmalloc((size_t)nst * sizeof(int));
    statuses = (int *)xmalloc((size_t)nst * sizeof(int));
    for (i = 0; i < nst; i++) {
        statuses[i] = 0;
    }
    for (i = 0; i < nst; i++) {
        int pfd[2] = {-1, -1};
        int pid;
        if (i < nst - 1) {
            if (v7_pipe(pfd) < 0) {
                err_printf("sh: pipe failed\n");
                break;
            }
        }
        pid = v7_fork();
        if (pid == 0) {
            if (prev_read >= 0) {
                v7_dup2(prev_read, 0);
                v7_close(prev_read);
            }
            if (i < nst - 1) {
                v7_close(pfd[0]);
                if (pfd[1] != 1) {
                    v7_dup2(pfd[1], 1);
                    v7_close(pfd[1]);
                }
            }
            {
                int st = exec_node(n->stages[i], 0);
                v7_exit(st & 0xff);
            }
        }
        pids[i] = pid;
        if (prev_read >= 0) {
            v7_close(prev_read);
            prev_read = -1;
        }
        if (i < nst - 1) {
            v7_close(pfd[1]);
            prev_read = pfd[0];
        }
    }
    if (prev_read >= 0) {
        v7_close(prev_read);
    }
    remaining = nst;
    while (remaining > 0) {
        int st = 0;
        int w = v7_wait(&st);
        if (w < 0) {
            break;
        }
        remaining--;
        for (i = 0; i < nst; i++) {
            if (pids[i] == w) {
                statuses[i] = convert_wait_status(st);
                break;
            }
        }
    }
    status = statuses[nst - 1];
    if (n->negate) {
        status = status == 0 ? 1 : 0;
    }
    free(pids);
    free(statuses);
    return status;
}

static int exec_if(Node *n, int ignore_e)
{
    int st;
    no_errexit++;
    st = exec_node(n->cond, 1);
    no_errexit--;
    if (st == 0) {
        return exec_node(n->then_body, ignore_e);
    }
    if (n->else_body != NULL) {
        return exec_node(n->else_body, ignore_e);
    }
    return 0;
}

static int exec_while(Node *n, int ignore_e)
{
    int status = 0;
    for (;;) {
        int c;
        no_errexit++;
        c = exec_node(n->cond, 1);
        no_errexit--;
        if (n->is_until) {
            c = !c;
        }
        if (c != 0) {
            break;
        }
        status = exec_node(n->body, ignore_e);
        if (break_count > 0) {
            break_count--;
            if (break_count > 0) {
                return status;
            }
            break;
        }
        if (continue_count > 0) {
            continue_count--;
            if (continue_count > 0) {
                return status;
            }
            continue;
        }
        if (return_flag) {
            break;
        }
    }
    return status;
}

static int exec_for(Node *n, int ignore_e)
{
    StrVec words;
    int i;
    int status = 0;

    sv_init(&words);
    if (n->for_has_in) {
        for (i = 0; i < n->nfor_words; i++) {
            expand_word_to_fields(n->for_words[i], &words);
        }
    } else {
        for (i = 0; i < pos_count; i++) {
            sv_push(&words, pos_params[i]);
        }
    }
    for (i = 0; i < words.len; i++) {
        var_set_keep_export(n->for_var, words.items[i]);
        status = exec_node(n->for_body, ignore_e);
        if (break_count > 0) {
            break_count--;
            if (break_count > 0) {
                break;
            }
            break;
        }
        if (continue_count > 0) {
            continue_count--;
            if (continue_count > 0) {
                break;
            }
            continue;
        }
        if (return_flag) {
            break;
        }
    }
    return status;
}

static int exec_case(Node *n, int ignore_e)
{
    char *word = expand_to_string(n->case_word);
    CaseItem *ci;
    int status = 0;
    int matched = 0;

    for (ci = n->cases; ci != NULL && !matched; ci = ci->next) {
        int j;
        for (j = 0; j < ci->npatterns; j++) {
            char *pat = expand_to_string(ci->patterns[j]);
            int ok = fnmatch_pattern(pat, word, 0);
            free(pat);
            if (ok) {
                status = exec_node(ci->body, ignore_e);
                matched = 1;
                break;
            }
        }
    }
    free(word);
    return status;
}

static int exec_node(Node *n, int ignore_e)
{
    if (n == NULL) {
        return 0;
    }
    switch (n->kind) {
    case NK_SIMPLE: {
        int st = exec_simple(n->simple, ignore_e);
        run_pending_traps();
        return st;
    }
    case NK_LIST:
        return exec_list(n, ignore_e);
    case NK_AND:
    case NK_OR:
        return exec_and_or(n, ignore_e);
    case NK_PIPE:
        return exec_pipeline(n, ignore_e);
    case NK_IF:
        return exec_if(n, ignore_e);
    case NK_WHILE:
        return exec_while(n, ignore_e);
    case NK_FOR:
        return exec_for(n, ignore_e);
    case NK_CASE:
        return exec_case(n, ignore_e);
    case NK_GROUP:
        return exec_node(n->body, ignore_e);
    case NK_SUBSHELL: {
        int pid = v7_fork();
        if (pid == 0) {
            int st = exec_node(n->body, ignore_e);
            v7_exit(st & 0xff);
        }
        if (pid < 0) {
            return 1;
        }
        return wait_for_pid(pid);
    }
    case NK_FUNC:
        func_define(n->func_name, n->body);
        return 0;
    default:
        return 0;
    }
}

static void run_pending_traps(void)
{
    int sig;
    if (trap_running)
        return;
    trap_running = 1;
    for (sig = 1; sig < 32; sig++) {
        if (trap_pending[sig] && traps[sig] != NULL) {
            char *t = xstrdup(traps[sig]);
            trap_pending[sig] = 0;
            if (t[0] != '\0')
                eval_in_current(t, strlen(t));
            free(t);
        }
    }
    trap_running = 0;
}

static int eval_in_current(const char *text, size_t len)
{
    Parser p;
    Node *n;

    memset(&p, 0, sizeof(p));
    p.lx.src = text;
    p.lx.len = len;
    p.lx.pos = 0;
    n = parse_program(&p);
    if (p.error) {
        if (!p.incomplete) {
            err_printf("sh: syntax error\n");
        } else {
            err_printf("sh: unexpected end of file\n");
        }
        return 2;
    }
    return exec_node(n, 0);
}

static int eval_text(const char *text, size_t len)
{
    return eval_in_current(text, len);
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */

static int read_all_fd(int fd, Buf *out)
{
    char tmp[512];
    int n;
    buf_init(out);
    while ((n = v7_read(fd, tmp, sizeof(tmp))) > 0) {
        buf_putn(out, tmp, (size_t)n);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int status = 0;

    import_environment();
    if (argc > 0 && argv[0] != NULL) {
        shell_name = argv[0];
    }
    if (argc >= 2 && argv[1][0] == '-' && argv[1][1] == 'c') {
        const char *cmd = argc >= 3 ? argv[2] : "";
        if (argc >= 4) {
            shell_name = argv[3];
            set_positional(argv + 4, argc - 4);
        }
        status = eval_in_current(cmd, strlen(cmd));
        last_status = status;
        run_exit_trap();
        return status & 0xff;
    }
    if (argc >= 2 && argv[1][0] != '-') {
        int fd;
        Buf content;
        shell_name = argv[1];
        if (argc > 2) {
            set_positional(argv + 2, argc - 2);
        }
        fd = v7_open(argv[1], V7_O_RDONLY);
        if (fd < 0) {
            err_printf("sh: cannot open %s\n", argv[1]);
            return 127;
        }
        read_all_fd(fd, &content);
        v7_close(fd);
        {
            char *text = buf_take(&content);
            status = eval_in_current(text, strlen(text));
            free(text);
        }
        last_status = status;
        run_exit_trap();
        return status & 0xff;
    }
    {
        Buf accum;
        if (shell_name != NULL && shell_name[0] == '-') {
            const char *home = var_get("HOME");
            char path[512];
            int fd = -1;
            if (home != NULL && home[0] != '\0') {
                snprintf(path, sizeof(path), "%s/.profile", home);
                fd = v7_open(path, V7_O_RDONLY);
            }
            if (fd < 0) {
                fd = v7_open(".profile", V7_O_RDONLY);
            }
            if (fd >= 0) {
                Buf prof;
                read_all_fd(fd, &prof);
                v7_close(fd);
                {
                    char *ptext = buf_take(&prof);
                    status = eval_in_current(ptext, strlen(ptext));
                    free(ptext);
                }
                last_status = status;
            }
        }
        buf_init(&accum);
        for (;;) {
            char c;
            int n = v7_read(0, &c, 1);
            if (n <= 0) {
                break;
            }
            buf_putc(&accum, c);
            if (c == '\n') {
                Parser p;
                Node *node;
                memset(&p, 0, sizeof(p));
                p.lx.src = accum.data;
                p.lx.len = accum.len;
                p.lx.pos = 0;
                node = parse_program(&p);
                if (p.error && p.incomplete) {
                    continue;
                }
                if (!p.error) {
                    status = exec_node(node, 0);
                    last_status = status;
                    buf_clear(&accum);
                } else {
                    buf_clear(&accum);
                }
            }
        }
        if (accum.len > 0) {
            Parser p;
            Node *node;
            memset(&p, 0, sizeof(p));
            p.lx.src = accum.data;
            p.lx.len = accum.len;
            p.lx.pos = 0;
            node = parse_program(&p);
            if (p.error) {
                err_printf("sh: syntax error\n");
                status = 2;
            } else {
                status = exec_node(node, 0);
            }
            last_status = status;
        }
        if (traps[0] != NULL) {
            run_exit_trap();
        }
        return status & 0xff;
    }
}
