#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings Core - Ядро приложения
"""

# Важно: сначала тянем torch (models), затем PyQt (constants), иначе torch падает,
# если импортировать его после PyQt на Windows.
from .models import (
    TORCH_AVAILABLE, TORCH_IMPORT_ERROR,
    TORCHVISION_MODELS_AVAILABLE, TORCHVISION_MODELS_IMPORT_ERROR,
    get_device, load_stage2_model, load_stage2_portable_model, load_subpixel_model
)

from .constants import (
    APP_NAME, APP_VERSION, APP_AUTHOR, APP_MAX_URL, APP_TELEGRAM_LABEL, APP_TELEGRAM_URL,
    APP_GITHUB_REPO, APP_GITHUB_RELEASES_API_URL, APP_GITHUB_RELEASES_LIST_API_URL,
    APP_GITHUB_RELEASES_HTML_URL, APP_UPDATE_FEED_URL,
    NUM_POINTS,
    COLOR_NORMAL, COLOR_PROBLEM, COLOR_SELECTED,
    COLOR_WING_LABEL, COLOR_WING_OK, COLOR_WING_PROBLEM,
    COLOR_YOLO, COLOR_STAGE1, COLOR_STAGE2, COLOR_GT,
    DEFAULT_POINT_RADIUS, DEFAULT_TEXT_SIZE,
    BREEDS, CLASSIC_BREEDS, BREED_NAMES_RU, BREED_SHORT_NAMES_RU, BREED_COLORS_HEX,
    ALLOWED_IMAGE_EXTENSIONS, TERGITE_COLOR_OPTIONS, format_breed_ru,
    INDEX_POINTS, YOLO_TO_WINGSDIG,
    STAGE2_PORTABLE_CROP_SIZE, STAGE2_PORTABLE_CROP_HALF,
    STAGE2_PORTABLE_ITERATIONS, STAGE2_PORTABLE_MAX_OFFSET
)

from .calculations import (
    calculate_ci, calculate_dsa, calculate_hi,
    ci_to_alpatov, ci_to_alpatov_classic,
    calculate_ruttner_classes, check_wing_orientation, calculate_breed_distance,
    get_breed_scores, calculate_breed_probability, calculate_breed_probability_parts,
    P4_STYLE_BALANCED, P4_STYLE_KARTASHOV, P4_STYLE_CBEEWING,
    P4_STYLE_LABELS, P4_STYLE_SHORT_LABELS,
    normalize_p4_style, p4_style_delta_span, apply_p4_style_to_points,
)

from .data_models import (
    WingPoint, BBox, Wing, ImageData, EditMode
)

from .aek_io import (
    parse_aek_file, load_aek_into_image, save_aek_from_image, save_aek_from_wings
)

from .breed_standards import (
    DEFAULT_BREEDS,
    CBEEWING_MELLIFERA_BOUNDS,
    get_all_breed_entries,
    get_cbeewing_preset_entries,
    apply_breed_entries,
    reset_breed_standards_to_defaults,
    load_custom_breed_standards,
    has_custom_breed_standards,
    get_active_primary_breeds,
    explain_wing_out_of_standard,
)

from .colony_analysis import (
    BREED_SCORE_MODE_EXCEL,
    BREED_SCORE_MODE_THRESHOLD_90,
    normalize_breed_score_mode,
    calculate_breed_match_score,
    ColonyAnalysisService,
    ColonyAnalysisResult,
    analyze_colony,
)

from .hardware_profiler import (
    HardwareProfiler, HardwareSpecs, ComputeProfile, POWER_MODES
)

from .image_split import SplitRegion

from .update_manager import (
    parse_semver,
    compare_versions,
    classify_version_relation,
    fetch_available_releases,
    fetch_update_bundle,
    resolve_release_sha256,
    load_update_prefs,
    save_update_prefs,
)

from .ai_interpreter import (
    DEFAULT_AI_BASE_URL,
    DEFAULT_AI_PRIMARY_MODEL,
    DEFAULT_AI_FALLBACK_MODEL,
    resolve_effective_ai_config,
    request_ai_interpretation,
    build_colony_ai_payload,
    build_apiary_ai_payload,
    build_offline_human_explanation,
    render_ai_markdown_to_html,
)

__all__ = [
    # models (torch first)
    'TORCH_AVAILABLE', 'TORCH_IMPORT_ERROR',
    'TORCHVISION_MODELS_AVAILABLE', 'TORCHVISION_MODELS_IMPORT_ERROR',
    'get_device', 'load_stage2_model', 'load_stage2_portable_model', 'load_subpixel_model',
    # constants
    'APP_NAME', 'APP_VERSION', 'APP_AUTHOR', 'APP_MAX_URL', 'APP_TELEGRAM_LABEL', 'APP_TELEGRAM_URL',
    'APP_GITHUB_REPO', 'APP_GITHUB_RELEASES_API_URL', 'APP_GITHUB_RELEASES_LIST_API_URL',
    'APP_GITHUB_RELEASES_HTML_URL', 'APP_UPDATE_FEED_URL', 'NUM_POINTS',
    'COLOR_NORMAL', 'COLOR_PROBLEM', 'COLOR_SELECTED',
    'COLOR_WING_LABEL', 'COLOR_WING_OK', 'COLOR_WING_PROBLEM',
    'COLOR_YOLO', 'COLOR_STAGE1', 'COLOR_STAGE2', 'COLOR_GT',
    'DEFAULT_POINT_RADIUS', 'DEFAULT_TEXT_SIZE',
    'BREEDS', 'CLASSIC_BREEDS', 'BREED_NAMES_RU', 'BREED_SHORT_NAMES_RU', 'BREED_COLORS_HEX',
    'ALLOWED_IMAGE_EXTENSIONS', 'TERGITE_COLOR_OPTIONS', 'format_breed_ru',
    'INDEX_POINTS', 'YOLO_TO_WINGSDIG',
    'STAGE2_PORTABLE_CROP_SIZE', 'STAGE2_PORTABLE_CROP_HALF',
    'STAGE2_PORTABLE_ITERATIONS', 'STAGE2_PORTABLE_MAX_OFFSET',
    # calculations
    'calculate_ci', 'calculate_dsa', 'calculate_hi',
    'ci_to_alpatov', 'ci_to_alpatov_classic',
    'calculate_ruttner_classes', 'check_wing_orientation', 'calculate_breed_distance',
    'get_breed_scores', 'calculate_breed_probability', 'calculate_breed_probability_parts',
    'P4_STYLE_BALANCED', 'P4_STYLE_KARTASHOV', 'P4_STYLE_CBEEWING',
    'P4_STYLE_LABELS', 'P4_STYLE_SHORT_LABELS',
    'normalize_p4_style', 'p4_style_delta_span', 'apply_p4_style_to_points',
    # data_models
    'WingPoint', 'BBox', 'Wing', 'ImageData', 'EditMode',
    # aek_io
    'parse_aek_file', 'load_aek_into_image', 'save_aek_from_image', 'save_aek_from_wings',
    # breed_standards
    'DEFAULT_BREEDS', 'CBEEWING_MELLIFERA_BOUNDS',
    'get_all_breed_entries', 'get_cbeewing_preset_entries', 'apply_breed_entries',
    'reset_breed_standards_to_defaults', 'load_custom_breed_standards',
    'has_custom_breed_standards', 'get_active_primary_breeds',
    'explain_wing_out_of_standard',
    # colony_analysis
    'BREED_SCORE_MODE_EXCEL', 'BREED_SCORE_MODE_THRESHOLD_90',
    'normalize_breed_score_mode', 'calculate_breed_match_score',
    'ColonyAnalysisService', 'ColonyAnalysisResult', 'analyze_colony',
    # hardware_profiler
    'HardwareProfiler', 'HardwareSpecs', 'ComputeProfile', 'POWER_MODES',
    # image_split
    'SplitRegion',
    # update_manager
    'parse_semver', 'compare_versions', 'classify_version_relation',
    'fetch_available_releases', 'fetch_update_bundle', 'resolve_release_sha256',
    'load_update_prefs', 'save_update_prefs',
    # ai_interpreter
    'DEFAULT_AI_BASE_URL', 'DEFAULT_AI_PRIMARY_MODEL', 'DEFAULT_AI_FALLBACK_MODEL',
    'resolve_effective_ai_config', 'request_ai_interpretation',
    'build_colony_ai_payload', 'build_apiary_ai_payload',
    'build_offline_human_explanation', 'render_ai_markdown_to_html',
]
