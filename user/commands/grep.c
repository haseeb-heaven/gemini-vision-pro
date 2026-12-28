/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of grep(1) with POSIX BRE/ERE matching. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum node_type {
    N_LIT,
    N_ANY,
    N_CLASS,
    N_BOL,
    N_EOL,
    N_CONCAT,
    N_ALT,
    N_STAR,
    N_PLUS,
    N_OPT,
    N_REPEAT,
    N_EMPTY
};

struct node {
    int type;
    char ch;
    unsigned char set[32];
    int neg;
    int min_rep;
    int max_rep;
    struct node *a;
    struct node *b;
};

#define ARENA_MAX 1024
static struct node arena[ARENA_MAX];
static int arena_used;

static struct node *new_node(int type)
{
    struct node *n;
    if (arena_used >= ARENA_MAX)
        return NULL;
    n = &arena[arena_used++];
    memset(n, 0, sizeof(*n));
    n->type = type;
    return n;
}

static int set_test(const unsigned char *set, unsigned char c)
{
    return (set[c / 8] & (1U << (c % 8))) != 0;
}

static void set_add(unsigned char *set, unsigned char c)
{
    set[c / 8] |= (unsigned char)(1U << (c % 8));
}

static int lower(int c)
{
    return (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
}

static void add_pos(int *out, int *cnt, int pos)
{
    int i;
    for (i = 0; i < *cnt; i++)
        if (out[i] == pos)
            return;
    if (*cnt < 1024)
        out[(*cnt)++] = pos;
}

static void match_node(struct node *n, const char *s, int len, int pos,
                       int *out, int *cnt, int icase);

static void match_concat_child(struct node *child, struct node *rest,
                               const char *s, int len, int pos,
                               int *out, int *cnt, int icase)
{
    int mid[1024];
    int midc = 0;
    int i;

    match_node(child, s, len, pos, mid, &midc, icase);
    if (rest == NULL) {
        for (i = 0; i < midc; i++)
            add_pos(out, cnt, mid[i]);
        return;
    }
    for (i = 0; i < midc; i++)
        match_node(rest, s, len, mid[i], out, cnt, icase);
}

static void match_node(struct node *n, const char *s, int len, int pos,
                       int *out, int *cnt, int icase)
{
    if (n == NULL)
        return;
    switch (n->type) {
    case N_LIT:
        if (pos < len) {
            int c = (unsigned char)s[pos];
            int want = (unsigned char)n->ch;
            if (icase) {
                c = lower(c);
                want = lower(want);
            }
            if (c == want)
                add_pos(out, cnt, pos + 1);
        }
        break;
    case N_ANY:
        if (pos < len)
            add_pos(out, cnt, pos + 1);
        break;
    case N_CLASS:
        if (pos < len) {
            unsigned char c = (unsigned char)s[pos];
            int hit;
            if (icase && c >= 'A' && c <= 'Z')
                c = (unsigned char)lower(c);
            hit = set_test(n->set, c);
            if (icase && !hit) {
                char alt = (char)(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
                hit = set_test(n->set, (unsigned char)alt);
            }
            if (n->neg)
                hit = !hit;
            if (hit)
                add_pos(out, cnt, pos + 1);
        }
        break;
    case N_BOL:
        if (pos == 0)
            add_pos(out, cnt, pos);
        break;
    case N_EOL:
        if (pos == len)
            add_pos(out, cnt, pos);
        break;
    case N_CONCAT:
        match_concat_child(n->a, n->b, s, len, pos, out, cnt, icase);
        break;
    case N_ALT:
        match_node(n->a, s, len, pos, out, cnt, icase);
        match_node(n->b, s, len, pos, out, cnt, icase);
        break;
    case N_STAR:
    case N_PLUS: {
        int cur[1024];
        int curc = 0;
        int next[1024];
        int nextc;
        int i, iter;
        if (n->type == N_PLUS) {
            match_node(n->a, s, len, pos, cur, &curc, icase);
        } else {
            add_pos(cur, &curc, pos);
        }
        for (iter = 0; iter < len - pos + 2; iter++) {
            nextc = 0;
            for (i = 0; i < curc; i++)
                match_node(n->a, s, len, cur[i], next, &nextc, icase);
            if (nextc == 0)
                break;
            {
                int added = 0;
                for (i = 0; i < nextc; i++) {
                    int before = curc;
                    add_pos(cur, &curc, next[i]);
                    if (curc != before)
                        added = 1;
                }
                if (!added)
                    break;
            }
        }
        for (i = 0; i < curc; i++)
            add_pos(out, cnt, cur[i]);
        break;
    }
    case N_OPT:
        add_pos(out, cnt, pos);
        match_node(n->a, s, len, pos, out, cnt, icase);
        break;
    case N_REPEAT: {
        int cur[1024];
        int curc = 0;
        int next[1024];
        int nextc;
        int i, iter;
        int limit = n->max_rep < 0 ? len + 1 : n->max_rep;
        if (n->max_rep >= 0 && n->max_rep < n->min_rep) {
            break;
        }
        add_pos(cur, &curc, pos);
        if (n->min_rep == 0) {
            add_pos(out, cnt, pos);
        }
        for (iter = 1; iter <= limit && curc > 0; iter++) {
            nextc = 0;
            for (i = 0; i < curc; i++) {
                match_node(n->a, s, len, cur[i], next, &nextc, icase);
            }
            if (nextc == 0) {
                break;
            }
            curc = 0;
            for (i = 0; i < nextc; i++) {
                add_pos(cur, &curc, next[i]);
            }
            if (iter >= n->min_rep) {
                for (i = 0; i < curc; i++) {
                    add_pos(out, cnt, cur[i]);
                }
            }
        }
        break;
    }
    case N_EMPTY:
        add_pos(out, cnt, pos);
        break;
    }
}

static struct node *parse_alt(const char **pp, int ere);
static int icase_global = 0;

static void class_add_char(struct node *n, unsigned char c)
{
    set_add(n->set, c);
    if (icase_global) {
        set_add(n->set, (unsigned char)lower(c));
        if (c >= 'a' && c <= 'z') {
            set_add(n->set, (unsigned char)(c - 'a' + 'A'));
        }
    }
}

static int class_char_matches(const char *name, size_t len, int c)
{
    int digit = c >= '0' && c <= '9';
    int upper = c >= 'A' && c <= 'Z';
    int lowerc = c >= 'a' && c <= 'z';
    int alpha = upper || lowerc;

    if (len == 5 && strncmp(name, "alpha", 5) == 0) return alpha;
    if (len == 5 && strncmp(name, "digit", 5) == 0) return digit;
    if (len == 5 && strncmp(name, "alnum", 5) == 0) return alpha || digit;
    if (len == 5 && strncmp(name, "upper", 5) == 0) return upper;
    if (len == 5 && strncmp(name, "lower", 5) == 0) return lowerc;
    if (len == 5 && strncmp(name, "space", 5) == 0)
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    if (len == 5 && strncmp(name, "blank", 5) == 0) return c == ' ' || c == '\t';
    if (len == 5 && strncmp(name, "cntrl", 5) == 0) return c < 0x20 || c == 0x7f;
    if (len == 5 && strncmp(name, "graph", 5) == 0) return c > 0x20 && c < 0x7f;
    if (len == 5 && strncmp(name, "print", 5) == 0) return c >= 0x20 && c < 0x7f;
    if (len == 5 && strncmp(name, "punct", 5) == 0)
        return c > 0x20 && c < 0x7f && !alpha && !digit;
    if (len == 6 && strncmp(name, "xdigit", 6) == 0)
        return digit || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    return 0;
}

static void class_add_named(struct node *n, const char *name, size_t len)
{
    int c;

    for (c = 0; c < 128; c++) {
        if (class_char_matches(name, len, c)) {
            class_add_char(n, (unsigned char)c);
        }
    }
}

static void parse_class(const char **pp, struct node *n)
{
    const char *p = *pp;
    int neg = 0;
    int first = 1;

    p++;
    if (*p == '^') {
        neg = 1;
        p++;
    }
    while (*p != '\0' && (*p != ']' || first)) {
        unsigned char start;
        if (*p == '[' && p[1] == ':') {
            const char *name = p + 2;
            const char *end = name;
            while (*end != '\0' && !(end[0] == ':' && end[1] == ']')) {
                end++;
            }
            if (end[0] == ':' && end[1] == ']') {
                class_add_named(n, name, (size_t)(end - name));
                p = end + 2;
                first = 0;
                continue;
            }
        }
        start = (unsigned char)*p++;
        if (*p == '-' && p[1] != ']' && p[1] != '\0') {
            unsigned char end;
            p++;
            end = (unsigned char)*p++;
            while (start <= end) {
                class_add_char(n, start);
                start++;
            }
        } else {
            class_add_char(n, start);
        }
        first = 0;
    }
    if (*p == ']')
        p++;
    n->neg = neg;
    *pp = p;
}

static struct node *parse_atom(const char **pp, int ere)
{
    const char *p = *pp;
    struct node *n;

    if (*p == '\0') {
        return new_node(N_EMPTY);
    }
    if (*p == '(' && ere) {
        p++;
        *pp = p;
        n = parse_alt(pp, ere);
        if (**pp == ')')
            (*pp)++;
        return n;
    }
    if (p[0] == '\\' && p[1] == '(' && !ere) {
        p += 2;
        *pp = p;
        n = parse_alt(pp, ere);
        if ((*pp)[0] == '\\' && (*pp)[1] == ')')
            *pp += 2;
        return n;
    }
    if (*p == '[') {
        n = new_node(N_CLASS);
        parse_class(pp, n);
        return n;
    }
    if (*p == '.') {
        (*pp)++;
        return new_node(N_ANY);
    }
    if (*p == '^') {
        (*pp)++;
        return new_node(N_BOL);
    }
    if (*p == '$') {
        (*pp)++;
        return new_node(N_EOL);
    }
    if (*p == '\\' && p[1] != '\0') {
        p++;
        if (!ere && (*p == '+' || *p == '?' || *p == '|')) {
            n = new_node(N_LIT);
            n->ch = *p;
            (*pp) = p + 1;
            return n;
        }
        n = new_node(N_LIT);
        n->ch = *p;
        (*pp) = p + 1;
        return n;
    }
    n = new_node(N_LIT);
    n->ch = *p;
    (*pp) = p + 1;
    return n;
}

static int parse_brace_repeat(const char **pp, int ere, int *min_out, int *max_out)
{
    const char *p = *pp;
    int min = 0;
    int max = 0;
    int digits = 0;

    if (ere) {
        if (*p != '{')
            return 0;
        p++;
    } else {
        if (!(p[0] == '\\' && p[1] == '{'))
            return 0;
        p += 2;
    }
    while (*p >= '0' && *p <= '9') {
        min = min * 10 + (*p++ - '0');
        digits++;
    }
    if (digits == 0)
        return 0;
    max = min;
    if (*p == ',') {
        int d2 = 0;
        p++;
        max = 0;
        while (*p >= '0' && *p <= '9') {
            max = max * 10 + (*p++ - '0');
            d2++;
        }
        if (d2 == 0)
            max = -1;
    }
    if (ere) {
        if (*p != '}')
            return 0;
        p++;
    } else {
        if (!(p[0] == '\\' && p[1] == '}'))
            return 0;
        p += 2;
    }
    *pp = p;
    *min_out = min;
    *max_out = max;
    return 1;
}

static struct node *parse_repeat(const char **pp, int ere)
{
    struct node *n = parse_atom(pp, ere);
    for (;;) {
        const char *p = *pp;
        int kind = 0;
        int min_rep = 0;
        int max_rep = 0;
        if (*p == '*')
            kind = 1;
        else if (ere && *p == '+')
            kind = 2;
        else if (ere && *p == '?')
            kind = 3;
        else if (!ere && p[0] == '\\' && p[1] == '+')
            kind = 2;
        else if (!ere && p[0] == '\\' && p[1] == '?')
            kind = 3;
        if (kind == 0) {
            if (parse_brace_repeat(pp, ere, &min_rep, &max_rep)) {
                struct node *q = new_node(N_REPEAT);
                q->a = n;
                q->min_rep = min_rep;
                q->max_rep = max_rep;
                n = q;
                continue;
            }
            break;
        }
        *pp = p + (kind == 1 ? 1 : 2);
        {
            struct node *q = new_node(kind == 1 ? N_STAR :
                                      kind == 2 ? N_PLUS : N_OPT);
            q->a = n;
            n = q;
        }
    }
    return n;
}

static struct node *parse_concat(const char **pp, int ere)
{
    struct node *head = NULL;

    while (**pp != '\0') {
        if (ere && **pp == '|')
            break;
        if (ere && **pp == ')')
            break;
        if (!ere && (*pp)[0] == '\\' &&
            ((*pp)[1] == '|' || (*pp)[1] == ')'))
            break;
        {
            struct node *atom = parse_repeat(pp, ere);
            if (head == NULL) {
                head = atom;
            } else {
                struct node *cat = new_node(N_CONCAT);
                cat->a = head;
                cat->b = atom;
                head = cat;
            }
        }
    }
    if (head == NULL)
        head = new_node(N_EMPTY);
    return head;
}

static struct node *parse_alt(const char **pp, int ere)
{
    struct node *left = parse_concat(pp, ere);

    for (;;) {
        if (ere && **pp == '|') {
            (*pp)++;
        } else if (!ere && (*pp)[0] == '\\' && (*pp)[1] == '|') {
            *pp += 2;
        } else {
            break;
        }
        {
            struct node *right = parse_concat(pp, ere);
            struct node *alt = new_node(N_ALT);
            alt->a = left;
            alt->b = right;
            left = alt;
        }
    }
    return left;
}

static struct node *compile_regex(const char *pattern, int ere)
{
    const char *p = pattern;
    struct node *root;
    arena_used = 0;
    root = parse_alt(&p, ere);
    return root;
}

static int is_word_char(int c)
{
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') || c == '_';
}

static int regex_match_ex(struct node *root, const char *line, int len,
                          int whole_line, int word_match)
{
    int pos;
    int ends[1024];
    int endc;
    int i;

    for (pos = 0; pos <= len; pos++) {
        if (whole_line && pos != 0)
            break;
        endc = 0;
        match_node(root, line, len, pos, ends, &endc, icase_global);
        for (i = 0; i < endc; i++) {
            int end = ends[i];
            if (whole_line) {
                if (end == len)
                    return 1;
                continue;
            }
            if (!word_match) {
                return 1;
            }
            if ((pos == 0 || !is_word_char((unsigned char)line[pos - 1])) &&
                (end == len || !is_word_char((unsigned char)line[end]))) {
                return 1;
            }
        }
    }
    return 0;
}

static int fixed_match(const char *line, int len, const char *pattern,
                       int icase, int whole_line, int word_match)
{
    int plen = (int)strlen(pattern);
    int start;

    if (plen == 0) {
        if (whole_line)
            return len == 0;
        return 1;
    }
    if (whole_line && plen != len)
        return 0;
    for (start = 0; start + plen <= len; start++) {
        int k;
        int same = 1;
        for (k = 0; k < plen; k++) {
            int a = (unsigned char)line[start + k];
            int b = (unsigned char)pattern[k];
            if (icase) {
                a = lower(a);
                b = lower(b);
            }
            if (a != b) {
                same = 0;
                break;
            }
        }
        if (!same)
            continue;
        if (whole_line)
            return 1;
        if (!word_match)
            return 1;
        if ((start == 0 || !is_word_char((unsigned char)line[start - 1])) &&
            (start + plen == len || !is_word_char((unsigned char)line[start + plen]))) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    int ere = 0;
    int fixed = 0;
    int invert = 0;
    int count_only = 0;
    int line_no = 0;
    int quiet = 0;
    int list_files = 0;
    int icase = 0;
    int whole_line = 0;
    int word_match = 0;
    int i;
    const char *patterns[32];
    int npatterns = 0;
    char *files[64];
    int nfiles = 0;
    struct node *compiled[32];
    char lowerbuf[4096];
    int status = 1;

    for (i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] != '\0' &&
            strcmp(argv[i], "--") != 0) {
            const char *p = argv[i] + 1;
            while (*p != '\0') {
                switch (*p) {
                case 'E': ere = 1; break;
                case 'F': fixed = 1; break;
                case 'v': invert = 1; break;
                case 'c': count_only = 1; break;
                case 'n': line_no = 1; break;
                case 'q': quiet = 1; break;
                case 'l': list_files = 1; break;
                case 'i': icase = 1; break;
                case 'x': whole_line = 1; break;
                case 'w': word_match = 1; break;
                case 'e':
                    if (p[1] != '\0') {
                        if (npatterns < 32)
                            patterns[npatterns++] = p + 1;
                        p += strlen(p);
                        continue;
                    }
                    if (i + 1 < argc && npatterns < 32)
                        patterns[npatterns++] = argv[++i];
                    break;
                default:
                    break;
                }
                p++;
            }
        } else if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        } else {
            break;
        }
    }
    for (; i < argc; i++) {
        if (npatterns == 0 && nfiles == 0)
            patterns[npatterns++] = argv[i];
        else if (nfiles < 64)
            files[nfiles++] = argv[i];
    }
    if (npatterns == 0) {
        fprintf(stderr, "grep: missing pattern\n");
        return 2;
    }
    if (icase)
        icase_global = 1;
    for (i = 0; i < npatterns; i++) {
        if (!fixed) {
            compiled[i] = compile_regex(patterns[i], ere);
            if (icase_global) {
                /* Class and literal nodes check case at match time; the
                 * pattern literals are compared case-insensitively in
                 * match_node via icase parameter. */
            }
        } else {
            compiled[i] = NULL;
        }
    }
    if (nfiles == 0)
        files[nfiles++] = NULL;
    for (i = 0; i < nfiles && !(quiet && status == 0); i++) {
        FILE *fp = stdin;
        const char *fname = files[i];
        int lineno = 0;
        int match_count = 0;
        int file_matched = 0;

        if (fname != NULL && strcmp(fname, "-") != 0) {
            fp = fopen(fname, "r");
            if (fp == NULL) {
                fprintf(stderr, "grep: cannot open %s\n", fname);
                status = 2;
                continue;
            }
        }
        while (fgets(lowerbuf, sizeof(lowerbuf), fp) != NULL) {
            int len = (int)strlen(lowerbuf);
            int matched = 0;
            int j;
            while (len > 0 && (lowerbuf[len - 1] == '\n' ||
                               lowerbuf[len - 1] == '\r'))
                len--;
            lowerbuf[len] = '\0';
            lineno++;
            for (j = 0; j < npatterns && !matched; j++) {
                if (fixed) {
                    if (fixed_match(lowerbuf, len, patterns[j], icase,
                                    whole_line, word_match))
                        matched = 1;
                } else {
                    if (regex_match_ex(compiled[j], lowerbuf, len,
                                       whole_line, word_match))
                        matched = 1;
                }
            }
            if (invert)
                matched = !matched;
            if (matched) {
                file_matched = 1;
                match_count++;
                status = 0;
                if (quiet && status == 0)
                    break;
                if (list_files) {
                    printf("%s\n", fname != NULL ? fname : "(standard input)");
                    break;
                }
                if (!count_only) {
                    if (nfiles > 1 && fname != NULL)
                        printf("%s:", fname);
                    if (line_no)
                        printf("%d:", lineno);
                    printf("%s\n", lowerbuf);
                }
            }
        }
        if (count_only && !list_files && !quiet) {
            if (nfiles > 1 && fname != NULL)
                printf("%s:", fname);
            printf("%d\n", match_count);
        }
        (void)file_matched;
        if (fp != stdin)
            fclose(fp);
    }
    return status;
}
