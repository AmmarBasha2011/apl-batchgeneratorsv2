"""مولّد تلقائياً — مكتبة batchgeneratorsv2 لـ APL.

مكتبة batchgeneratorsv2 للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية batchgeneratorsv2، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

BATCHGENERATORSV2_FUNCS = {
    "باتشجينيراتورسف_2_بينتشماركس_فريد_قيم_فريد_بانداس": "batchgeneratorsv2.benchmarks.unique_values.unique_pandas",
    "باتشجينيراتورسف_2_بينتشماركس_فريد_قيم_فريد_بينكاونت": "batchgeneratorsv2.benchmarks.unique_values.unique_bincount",
    "باتشجينيراتورسف_2_بينتشماركس_فريد_قيم_فريد_تورتش": "batchgeneratorsv2.benchmarks.unique_values.unique_torch",
    "باتشجينيراتورسف_2_بينتشماركس_فريد_قيم_فريد_نبي": "batchgeneratorsv2.benchmarks.unique_values.unique_npy",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_باسيك_ترانسفورم": "batchgeneratorsv2.transforms.base.basic_transform.BasicTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_باسيك_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.base.basic_transform.BasicTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_باسيك_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.base.basic_transform.BasicTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_سيج_فقط_ترانسفورم": "batchgeneratorsv2.transforms.base.basic_transform.SegOnlyTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_سيج_فقط_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.base.basic_transform.SegOnlyTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_يماج_فقط_ترانسفورم": "batchgeneratorsv2.transforms.base.basic_transform.ImageOnlyTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_أساس_باسيك_ترانسفورم_يماج_فقط_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.base.basic_transform.ImageOnlyTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_بدّل_بدّل_اكسيس_ترانسفورم": "batchgeneratorsv2.transforms.spatial.transpose.TransposeAxesTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_بدّل_بدّل_اكسيس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.transpose.TransposeAxesTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_تشانيل_ميساليجنمينت_تشانيل_ميساليجنمينت_ترانسفورم": "batchgeneratorsv2.transforms.spatial.channel_misalignment.ChannelMisalignmentTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_تشانيل_ميساليجنمينت_تشانيل_ميساليجنمينت_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.channel_misalignment.ChannelMisalignmentTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_روت_90_روت_90_ترانسفورم": "batchgeneratorsv2.transforms.spatial.rot90.Rot90Transform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_روت_90_روت_90_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.rot90.Rot90Transform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سباتيال_إنشاء_افين_ماتريكس_2_د": "batchgeneratorsv2.transforms.spatial.spatial.create_affine_matrix_2d",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سباتيال_إنشاء_افين_ماتريكس_3_د": "batchgeneratorsv2.transforms.spatial.spatial.create_affine_matrix_3d",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سباتيال_سباتيال_ترانسفورم": "batchgeneratorsv2.transforms.spatial.spatial.SpatialTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سباتيال_سباتيال_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.spatial.SpatialTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_ريسامبل_سيج_تشانيل": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.resample_seg_channel",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_كورنير_جيوميتري": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.CornerGeometry",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_كورنير_جيوميتري_بوفير": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.CornerGeometry.buffer",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_كورنير_جيوميتري_فوكسيلس": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.CornerGeometry.voxels",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_كورنير_جيوميتري_كوردس": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.CornerGeometry.coords",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_كورنير_سامبلينج_سوبورتيد": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.corner_sampling_supported",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_لو_ريسولوتيون_سيمولات_لو_ريسولوتيون_ترانسفورم": "batchgeneratorsv2.transforms.spatial.low_resolution.SimulateLowResolutionTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_لو_ريسولوتيون_سيمولات_لو_ريسولوتيون_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.low_resolution.SimulateLowResolutionTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_ميرورينج_ميرور_ترانسفورم": "batchgeneratorsv2.transforms.spatial.mirroring.MirrorTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_ميرورينج_ميرور_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.spatial.mirroring.MirrorTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_بريغتنيس_جرادينت_بريغتنيس_جرادينت_اديتيف_ترانسفورم": "batchgeneratorsv2.transforms.local.brightness_gradient.BrightnessGradientAdditiveTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_بريغتنيس_جرادينت_بريغتنيس_جرادينت_اديتيف_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.local.brightness_gradient.BrightnessGradientAdditiveTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_ترانسفورم_لوكال_ترانسفورم": "batchgeneratorsv2.transforms.local.local_transform.LocalTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_ترانسفورم_لوكال_ترانسفورم_شغّل_ينتيربولاتيون": "batchgeneratorsv2.transforms.local.local_transform.LocalTransform.run_interpolation",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_ترانسفورم_لوكال_ترانسفورم_شغّل_ينتيربولاتيون_ينبلاك": "batchgeneratorsv2.transforms.local.local_transform.LocalTransform.run_interpolation_inplace",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_ترانسفورم_لوكال_ترانسفورم_ينفيرت_كيرنيل": "batchgeneratorsv2.transforms.local.local_transform.LocalTransform.invert_kernel",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_جاما_لوكال_جاما_ترانسفورم": "batchgeneratorsv2.transforms.local.local_gamma.LocalGammaTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_جاما_لوكال_جاما_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.local.local_gamma.LocalGammaTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_سموثينج_لوكال_سموثينج_ترانسفورم": "batchgeneratorsv2.transforms.local.local_smoothing.LocalSmoothingTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_سموثينج_لوكال_سموثينج_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.local.local_smoothing.LocalSmoothingTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_كونتراست_لوكال_كونتراست_ترانسفورم": "batchgeneratorsv2.transforms.local.local_contrast.LocalContrastTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_لوكال_لوكال_كونتراست_لوكال_كونتراست_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.local.local_contrast.LocalContrastTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_سيج_إلى_ونيهوت_موف_سيج_اس_واحد_هوت_إلى_بيانات_ترانسفورم": "batchgeneratorsv2.transforms.nnunet.seg_to_onehot.MoveSegAsOneHotToDataTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_سيج_إلى_ونيهوت_موف_سيج_اس_واحد_هوت_إلى_بيانات_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.nnunet.seg_to_onehot.MoveSegAsOneHotToDataTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_ابلي_عشوائي_بيناري_وبيراتور_ترانسفورم": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.ApplyRandomBinaryOperatorTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_ابلي_عشوائي_بيناري_وبيراتور_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.ApplyRandomBinaryOperatorTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_بيناري_ديلاتيون_تورتش": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.binary_dilation_torch",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_بيناري_كلوسينج_تورتش": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.binary_closing_torch",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_بيناري_وبينينج_تورتش": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.binary_opening_torch",
    "باتشجينيراتورسف_2_ترانسفورمس_نونيت_عشوائي_بيناري_وبيراتور_بيناري_يروسيون_تورتش": "batchgeneratorsv2.transforms.nnunet.random_binary_operator.binary_erosion_torch",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_بلانك_ريكتانجل_بلانك_ريكتانجل_ترانسفورم": "batchgeneratorsv2.transforms.noise.blank_rectangle.BlankRectangleTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_بلانك_ريكتانجل_بلانك_ريكتانجل_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.noise.blank_rectangle.BlankRectangleTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_بلانك_ريكتانجل_كولور_فونكتيون_يكستراكتور": "batchgeneratorsv2.transforms.noise.blank_rectangle.ColorFunctionExtractor",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_جاوسيان_بلور_بلور_ديمينسيون": "batchgeneratorsv2.transforms.noise.gaussian_blur.blur_dimension",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_جاوسيان_بلور_جاوسيان_بلور_ترانسفورم": "batchgeneratorsv2.transforms.noise.gaussian_blur.GaussianBlurTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_جاوسيان_بلور_جاوسيان_بلور_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.noise.gaussian_blur.GaussianBlurTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_ريسيان_ريسيان_نويس_ترانسفورم": "batchgeneratorsv2.transforms.noise.rician.RicianNoiseTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_ريسيان_ريسيان_نويس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.noise.rician.RicianNoiseTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_شاربين_شاربينينج_ترانسفورم": "batchgeneratorsv2.transforms.noise.sharpen.SharpeningTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_شاربين_شاربينينج_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.noise.sharpen.SharpeningTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_وسيط_صفّي_وسيط_صفّي_ترانسفورم": "batchgeneratorsv2.transforms.noise.median_filter.MedianFilterTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_وسيط_صفّي_وسيط_صفّي_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.noise.median_filter.MedianFilterTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_احذف_لابيل_احذف_لابيل_ترانسفورم": "batchgeneratorsv2.transforms.utils.remove_label.RemoveLabelTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_بسيودو_2_د_كونفيرت_2_D_إلى_3_D_ترانسفورم": "batchgeneratorsv2.transforms.utils.pseudo2d.Convert2DTo3DTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_بسيودو_2_د_كونفيرت_2_D_إلى_3_D_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.utils.pseudo2d.Convert2DTo3DTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_بسيودو_2_د_كونفيرت_2_D_إلى_3_D_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.utils.pseudo2d.Convert2DTo3DTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_بسيودو_2_د_كونفيرت_3_D_إلى_2_D_ترانسفورم": "batchgeneratorsv2.transforms.utils.pseudo2d.Convert3DTo2DTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_بسيودو_2_د_كونفيرت_3_D_إلى_2_D_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.utils.pseudo2d.Convert3DTo2DTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_ديب_سوبيرفيسيون_دونسامبلينج_دونسامبل_سيج_فور_DS_ترانسفورم": "batchgeneratorsv2.transforms.utils.deep_supervision_downsampling.DownsampleSegForDSTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_سيج_إلى_ريجيونس_كونفيرت_سيجمينتاتيون_إلى_ريجيونس_ترانسفورم": "batchgeneratorsv2.transforms.utils.seg_to_regions.ConvertSegmentationToRegionsTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_عشوائي_عشوائي_ترانسفورم": "batchgeneratorsv2.transforms.utils.random.RandomTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_عشوائي_عشوائي_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.utils.random.RandomTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_عشوائي_عشوائي_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.utils.random.RandomTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_عشوائي_واحد_من_ترانسفورم": "batchgeneratorsv2.transforms.utils.random.OneOfTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كروبينج_سينتير_كروب": "batchgeneratorsv2.transforms.utils.cropping.center_crop",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كروبينج_كروب_تينسور": "batchgeneratorsv2.transforms.utils.cropping.crop_tensor",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كومبوس_تيميد_كومبوس_ترانسفورمس": "batchgeneratorsv2.transforms.utils.compose.TimedComposeTransforms",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كومبوس_تيميد_كومبوس_ترانسفورمس_ابلي": "batchgeneratorsv2.transforms.utils.compose.TimedComposeTransforms.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كومبوس_تيميد_كومبوس_ترانسفورمس_ريسيت_تيمينجس": "batchgeneratorsv2.transforms.utils.compose.TimedComposeTransforms.reset_timings",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كومبوس_كومبوس_ترانسفورمس": "batchgeneratorsv2.transforms.utils.compose.ComposeTransforms",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_كومبوس_كومبوس_ترانسفورمس_ابلي": "batchgeneratorsv2.transforms.utils.compose.ComposeTransforms.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_موف_تشانيلس_موف_تشانيلس_ترانسفورم": "batchgeneratorsv2.transforms.utils.move_channels.MoveChannelsTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_موف_تشانيلس_موف_تشانيلس_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.utils.move_channels.MoveChannelsTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_موف_تشانيلس_موف_تشانيلس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.utils.move_channels.MoveChannelsTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_نونيت_ماسكينج_ماسك_يماج_ترانسفورم": "batchgeneratorsv2.transforms.utils.nnunet_masking.MaskImageTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_وتيلس_نونيت_ماسكينج_ماسك_يماج_ترانسفورم_ابلي": "batchgeneratorsv2.transforms.utils.nnunet_masking.MaskImageTransform.apply",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_بريغتنيس_بريغتنيس_اديتيف_ترانسفورم": "batchgeneratorsv2.transforms.intensity.brightness.BrightnessAdditiveTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_بريغتنيس_بريغتنيس_اديتيف_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.brightness.BrightnessAdditiveTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_بريغتنيس_مولتيبليكاتيف_بريغتنيس_ترانسفورم": "batchgeneratorsv2.transforms.intensity.brightness.MultiplicativeBrightnessTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_بريغتنيس_مولتيبليكاتيف_بريغتنيس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.brightness.MultiplicativeBrightnessTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_جاما_جاما_ترانسفورم": "batchgeneratorsv2.transforms.intensity.gamma.GammaTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_جاما_جاما_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.gamma.GammaTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_جاوسيان_نويس_جاوسيان_نويس_ترانسفورم": "batchgeneratorsv2.transforms.intensity.gaussian_noise.GaussianNoiseTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_جاوسيان_نويس_جاوسيان_نويس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.gaussian_noise.GaussianNoiseTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_عشوائي_كليب_كوت_وف_اوتليرس_ترانسفورم": "batchgeneratorsv2.transforms.intensity.random_clip.CutOffOutliersTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_عشوائي_كليب_كوت_وف_اوتليرس_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.random_clip.CutOffOutliersTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_كونتراست_BG_كونتراست": "batchgeneratorsv2.transforms.intensity.contrast.BGContrast",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_كونتراست_BG_كونتراست_عينة_كونتراست": "batchgeneratorsv2.transforms.intensity.contrast.BGContrast.sample_contrast",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_كونتراست_كونتراست_ترانسفورم": "batchgeneratorsv2.transforms.intensity.contrast.ContrastTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_كونتراست_كونتراست_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.contrast.ContrastTransform.get_parameters",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_ينفيرسيون_ينفيرت_يماج_ترانسفورم": "batchgeneratorsv2.transforms.intensity.inversion.InvertImageTransform",
    "باتشجينيراتورسف_2_ترانسفورمس_ينتينسيتي_ينفيرسيون_ينفيرت_يماج_ترانسفورم_جلب_باراميتيرس": "batchgeneratorsv2.transforms.intensity.inversion.InvertImageTransform.get_parameters",
    "باتشجينيراتورسف_2_هيلبيرس_سكالار_نوع_عينة_سكالار": "batchgeneratorsv2.helpers.scalar_type.sample_scalar",
    "باتشجينيراتورسف_2_هيلبيرس_فت_كونف_إلى_نتوبل": "batchgeneratorsv2.helpers.fft_conv.to_ntuple",
    "باتشجينيراتورسف_2_هيلبيرس_فت_كونف_فت_كونف": "batchgeneratorsv2.helpers.fft_conv.fft_conv",
    "باتشجينيراتورسف_2_هيلبيرس_فت_كونف_كومبليكس_ضرب_مصفوفات": "batchgeneratorsv2.helpers.fft_conv.complex_matmul",
    "باتشجينيراتورسف_2_هيلبيرس_فت_كونف_يرفتن_سباتيال": "batchgeneratorsv2.helpers.fft_conv.irfftn_spatial",
}

BATCHGENERATORSV2_CONSTS = {
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_MAX_يكستينت": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.MAX_EXTENT",
    "باتشجينيراتورسف_2_ترانسفورمس_سباتيال_سيج_كورنير_سامبلينج_SCALE": "batchgeneratorsv2.transforms.spatial.seg_corner_sampling.SCALE",
    "باتشجينيراتورسف_2_ترانسفورمس_نويس_جاوسيان_بلور_افتراضي_ترونكات": "batchgeneratorsv2.transforms.noise.gaussian_blur.DEFAULT_TRUNCATE",
}

IMPORT_MODULES = ['batchgeneratorsv2', 'batchgeneratorsv2.benchmarks.unique_values', 'batchgeneratorsv2.helpers.fft_conv', 'batchgeneratorsv2.helpers.scalar_type', 'batchgeneratorsv2.transforms.base.basic_transform', 'batchgeneratorsv2.transforms.intensity.brightness', 'batchgeneratorsv2.transforms.intensity.contrast', 'batchgeneratorsv2.transforms.intensity.gamma', 'batchgeneratorsv2.transforms.intensity.gaussian_noise', 'batchgeneratorsv2.transforms.intensity.inversion', 'batchgeneratorsv2.transforms.intensity.random_clip', 'batchgeneratorsv2.transforms.local.brightness_gradient', 'batchgeneratorsv2.transforms.local.local_contrast', 'batchgeneratorsv2.transforms.local.local_gamma', 'batchgeneratorsv2.transforms.local.local_smoothing', 'batchgeneratorsv2.transforms.local.local_transform', 'batchgeneratorsv2.transforms.nnunet.random_binary_operator', 'batchgeneratorsv2.transforms.nnunet.seg_to_onehot', 'batchgeneratorsv2.transforms.noise.blank_rectangle', 'batchgeneratorsv2.transforms.noise.gaussian_blur', 'batchgeneratorsv2.transforms.noise.median_filter', 'batchgeneratorsv2.transforms.noise.rician', 'batchgeneratorsv2.transforms.noise.sharpen', 'batchgeneratorsv2.transforms.spatial.channel_misalignment', 'batchgeneratorsv2.transforms.spatial.low_resolution', 'batchgeneratorsv2.transforms.spatial.mirroring', 'batchgeneratorsv2.transforms.spatial.rot90', 'batchgeneratorsv2.transforms.spatial.seg_corner_sampling', 'batchgeneratorsv2.transforms.spatial.spatial', 'batchgeneratorsv2.transforms.spatial.transpose', 'batchgeneratorsv2.transforms.utils.compose', 'batchgeneratorsv2.transforms.utils.cropping', 'batchgeneratorsv2.transforms.utils.deep_supervision_downsampling', 'batchgeneratorsv2.transforms.utils.move_channels', 'batchgeneratorsv2.transforms.utils.nnunet_masking', 'batchgeneratorsv2.transforms.utils.pseudo2d', 'batchgeneratorsv2.transforms.utils.random', 'batchgeneratorsv2.transforms.utils.remove_label', 'batchgeneratorsv2.transforms.utils.seg_to_regions']
IMPORT_CHECK = r"(?<![\w.])(?:batchgeneratorsv2)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

BATCHGENERATORSV2_HELP = [
    "# batchgeneratorsv2 - مكتبة batchgeneratorsv2 للغة APL",
]

_BATCHGENERATORSV2_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _batchgeneratorsv2_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in BATCHGENERATORSV2_CONSTS:
        return BATCHGENERATORSV2_CONSTS[word]
    if word in BATCHGENERATORSV2_FUNCS:
        return BATCHGENERATORSV2_FUNCS[word] + (open_paren or "")
    return match.group(0)


def BATCHGENERATORSV2_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _BATCHGENERATORSV2_TOKEN.sub(_batchgeneratorsv2_replace, text)
