/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */

#include "ude/ude_theme.h"

#include <string.h>

/*
 * Built-in theme registry. The first two entries are the historical UDE
 * defaults so that pointer comparisons against ude_theme_dark() and
 * ude_theme_light() keep working; the rest are KDE-inspired palettes.
 */
static const ude_theme built_in_themes[] = {
    {
        .name = "Midnight",
        .desktop_top = {22, 66, 128},
        .desktop_bottom = {8, 28, 64},
        .desktop_glow = {70, 150, 230},
        .panel_background = {22, 26, 33},
        .panel_text = {239, 240, 241},
        .panel_text_muted = {152, 162, 174},
        .window_background = {30, 34, 42},
        .window_border = {56, 182, 255},
        .window_border_inactive = {52, 59, 70},
        .title_background = {38, 44, 54},
        .title_background_inactive = {28, 32, 39},
        .title_text = {239, 240, 241},
        .text = {239, 240, 241},
        .text_muted = {152, 162, 174},
        .accent = {56, 182, 255},
        .accent_text = {12, 18, 26},
        .button = {42, 48, 58},
        .button_hover = {56, 182, 255},
        .button_pressed = {41, 128, 185},
        .field = {22, 26, 33},
        .field_text = {239, 240, 241},
        .menu_background = {28, 33, 41},
        .menu_hover = {44, 118, 178},
        .icon_tile = {32, 42, 58},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
    },
    {
        .name = "Paper",
        .desktop_top = {60, 130, 200},
        .desktop_bottom = {24, 70, 130},
        .desktop_glow = {150, 205, 245},
        .panel_background = {216, 216, 216},
        .panel_text = {28, 28, 28},
        .panel_text_muted = {90, 90, 90},
        .window_background = {252, 252, 252},
        .window_border = {61, 174, 233},
        .window_border_inactive = {189, 195, 199},
        .title_background = {214, 214, 214},
        .title_background_inactive = {228, 228, 228},
        .title_text = {252, 252, 252},
        .text = {35, 38, 41},
        .text_muted = {110, 118, 126},
        .accent = {61, 174, 233},
        .accent_text = {252, 252, 252},
        .button = {232, 232, 232},
        .button_hover = {61, 174, 233},
        .button_pressed = {41, 128, 185},
        .field = {255, 255, 255},
        .field_text = {35, 38, 41},
        .menu_background = {252, 252, 252},
        .menu_hover = {147, 206, 233},
        .icon_tile = {61, 120, 174},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
    },
    {
        .name = "Breeze",
        .desktop_top = {86, 148, 196},
        .desktop_bottom = {36, 78, 120},
        .desktop_glow = {147, 206, 233},
        .panel_background = {239, 240, 241},
        .panel_text = {35, 38, 41},
        .panel_text_muted = {110, 118, 126},
        .window_background = {252, 252, 252},
        .window_border = {61, 174, 233},
        .window_border_inactive = {189, 195, 199},
        .title_background = {49, 54, 59},
        .title_background_inactive = {189, 195, 199},
        .title_text = {252, 252, 252},
        .text = {35, 38, 41},
        .text_muted = {110, 118, 126},
        .accent = {61, 174, 233},
        .accent_text = {252, 252, 252},
        .button = {239, 240, 241},
        .button_hover = {61, 174, 233},
        .button_pressed = {41, 128, 185},
        .field = {255, 255, 255},
        .field_text = {35, 38, 41},
        .menu_background = {252, 252, 252},
        .menu_hover = {147, 206, 233},
        .icon_tile = {61, 120, 174},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
        .corner_radius = 4,
    },
    {
        .name = "Breeze Dark",
        .desktop_top = {42, 58, 74},
        .desktop_bottom = {22, 30, 40},
        .desktop_glow = {61, 174, 233},
        .panel_background = {49, 54, 59},
        .panel_text = {239, 240, 241},
        .panel_text_muted = {160, 165, 170},
        .window_background = {35, 38, 41},
        .window_border = {61, 174, 233},
        .window_border_inactive = {75, 80, 85},
        .title_background = {42, 46, 50},
        .title_background_inactive = {35, 38, 41},
        .title_text = {239, 240, 241},
        .text = {239, 240, 241},
        .text_muted = {160, 165, 170},
        .accent = {61, 174, 233},
        .accent_text = {15, 19, 22},
        .button = {49, 54, 59},
        .button_hover = {61, 174, 233},
        .button_pressed = {41, 128, 185},
        .field = {24, 26, 28},
        .field_text = {239, 240, 241},
        .menu_background = {42, 46, 50},
        .menu_hover = {41, 128, 185},
        .icon_tile = {61, 90, 120},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
        .corner_radius = 4,
    },
    {
        .name = "Nord",
        .desktop_top = {46, 52, 64},
        .desktop_bottom = {36, 41, 51},
        .desktop_glow = {136, 192, 208},
        .panel_background = {59, 66, 82},
        .panel_text = {236, 239, 244},
        .panel_text_muted = {216, 222, 233},
        .window_background = {59, 66, 82},
        .window_border = {136, 192, 208},
        .window_border_inactive = {76, 86, 106},
        .title_background = {46, 52, 64},
        .title_background_inactive = {59, 66, 82},
        .title_text = {236, 239, 244},
        .text = {236, 239, 244},
        .text_muted = {216, 222, 233},
        .accent = {136, 192, 208},
        .accent_text = {46, 52, 64},
        .button = {67, 76, 94},
        .button_hover = {136, 192, 208},
        .button_pressed = {94, 129, 172},
        .field = {46, 52, 64},
        .field_text = {236, 239, 244},
        .menu_background = {59, 66, 82},
        .menu_hover = {94, 129, 172},
        .icon_tile = {76, 86, 106},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
    },
    {
        .name = "Solarized Light",
        .desktop_top = {253, 246, 227},
        .desktop_bottom = {238, 232, 213},
        .desktop_glow = {38, 139, 210},
        .panel_background = {238, 232, 213},
        .panel_text = {101, 123, 131},
        .panel_text_muted = {147, 161, 161},
        .window_background = {253, 246, 227},
        .window_border = {38, 139, 210},
        .window_border_inactive = {147, 161, 161},
        .title_background = {7, 54, 66},
        .title_background_inactive = {147, 161, 161},
        .title_text = {253, 246, 227},
        .text = {101, 123, 131},
        .text_muted = {147, 161, 161},
        .accent = {38, 139, 210},
        .accent_text = {253, 246, 227},
        .button = {238, 232, 213},
        .button_hover = {38, 139, 210},
        .button_pressed = {7, 54, 66},
        .field = {253, 246, 227},
        .field_text = {101, 123, 131},
        .menu_background = {238, 232, 213},
        .menu_hover = {181, 137, 0},
        .icon_tile = {38, 139, 210},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
    },
    {
        .name = "Dracula",
        .desktop_top = {40, 42, 54},
        .desktop_bottom = {30, 31, 41},
        .desktop_glow = {189, 147, 249},
        .panel_background = {33, 34, 44},
        .panel_text = {248, 248, 242},
        .panel_text_muted = {174, 177, 193},
        .window_background = {40, 42, 54},
        .window_border = {189, 147, 249},
        .window_border_inactive = {68, 71, 90},
        .title_background = {48, 50, 64},
        .title_background_inactive = {40, 42, 54},
        .title_text = {248, 248, 242},
        .text = {248, 248, 242},
        .text_muted = {174, 177, 193},
        .accent = {189, 147, 249},
        .accent_text = {40, 42, 54},
        .button = {68, 71, 90},
        .button_hover = {189, 147, 249},
        .button_pressed = {139, 233, 253},
        .field = {33, 34, 44},
        .field_text = {248, 248, 242},
        .menu_background = {48, 50, 64},
        .menu_hover = {98, 114, 164},
        .icon_tile = {98, 114, 164},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 1,
    },
    {
        .name = "High Contrast",
        .desktop_top = {0, 0, 0},
        .desktop_bottom = {0, 0, 0},
        .desktop_glow = {255, 255, 0},
        .panel_background = {0, 0, 0},
        .panel_text = {255, 255, 255},
        .panel_text_muted = {255, 255, 0},
        .window_background = {0, 0, 0},
        .window_border = {255, 255, 0},
        .window_border_inactive = {255, 255, 255},
        .title_background = {0, 0, 0},
        .title_background_inactive = {20, 20, 20},
        .title_text = {255, 255, 255},
        .text = {255, 255, 255},
        .text_muted = {255, 255, 0},
        .accent = {255, 255, 0},
        .accent_text = {0, 0, 0},
        .button = {20, 20, 20},
        .button_hover = {255, 255, 0},
        .button_pressed = {200, 200, 0},
        .field = {10, 10, 10},
        .field_text = {255, 255, 255},
        .menu_background = {0, 0, 0},
        .menu_hover = {90, 90, 0},
        .icon_tile = {40, 40, 0},
        .panel_height = 28,
        .title_height = 24,
        .border_width = 2,
    },
};

int ude_theme_count(void)
{
    return (int)(sizeof(built_in_themes) / sizeof(built_in_themes[0]));
}

const ude_theme *ude_theme_at(int index)
{
    if (index < 0 || index >= ude_theme_count())
        return ude_theme_dark();
    return &built_in_themes[index];
}

int ude_theme_index_of(const ude_theme *theme)
{
    if (theme == NULL)
        return 0;
    for (int index = 0; index < ude_theme_count(); index++) {
        if (&built_in_themes[index] == theme)
            return index;
    }
    return 0;
}

const ude_theme *ude_theme_by_name(const char *name)
{
    if (name == NULL)
        return NULL;
    for (int index = 0; index < ude_theme_count(); index++) {
        if (strcmp(built_in_themes[index].name, name) == 0)
            return &built_in_themes[index];
    }
    return NULL;
}

bool ude_theme_is_dark(const ude_theme *theme)
{
    const ude_theme *resolved = theme != NULL ? theme : ude_theme_dark();
    int luminance = ((int)resolved->window_background.red * 299 +
                     (int)resolved->window_background.green * 587 +
                     (int)resolved->window_background.blue * 114) /
                    1000;
    return luminance < 128;
}

const ude_theme *ude_theme_cycle(const ude_theme *theme, int direction)
{
    int count = ude_theme_count();
    int index = ude_theme_index_of(theme);
    if (direction == 0)
        direction = 1;
    index = (index + direction) % count;
    if (index < 0)
        index += count;
    return ude_theme_at(index);
}

const ude_theme *ude_theme_dark(void)
{
    return &built_in_themes[0];
}

const ude_theme *ude_theme_light(void)
{
    return &built_in_themes[1];
}

const ude_theme *ude_theme_breeze_dark(void)
{
    return ude_theme_by_name("Breeze Dark");
}

const ude_theme *ude_theme_breeze_light(void)
{
    return ude_theme_by_name("Breeze");
}

ude_color ude_theme_breeze_accent(void)
{
    ude_color accent = {61, 174, 233};
    return accent;
}
