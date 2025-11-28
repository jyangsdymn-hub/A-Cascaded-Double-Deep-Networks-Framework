import torch
import torch.nn as nn
from model import common


def conv(in_f, out_f, kernel_size, stride=1, bias=True, pad='zero', downsample_mode='stride'):
    downsampler = None
    if stride != 1 and downsample_mode != 'stride':
        if downsample_mode == 'avg':
            downsampler = nn.AvgPool2d(stride, stride)
        elif downsample_mode == 'max':
            downsampler = nn.MaxPool2d(stride, stride)
        else:
            raise AssertionError('downsample_mode must be stride/avg/max')
        stride = 1

    padder = None
    to_pad = (kernel_size - 1) // 2
    if pad == 'reflection':
        padder = nn.ReflectionPad2d(to_pad)
        to_pad = 0
    elif pad == 'zero':
        pass
    else:
        raise AssertionError("pad must be 'zero' or 'reflection'")

    convolver = nn.Conv2d(in_f, out_f, kernel_size, stride, padding=to_pad, bias=bias)
    layers = [x for x in [padder, convolver, downsampler] if x is not None]
    return nn.Sequential(*layers)


class ListModule(nn.Module):
    def __init__(self, *args):
        super(ListModule, self).__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def __getitem__(self, idx):
        if idx >= len(self._modules):
            raise IndexError('index {} is out of range'.format(idx))
        if idx < 0:
            idx = len(self) + idx
        it = iter(self._modules.values())
        for _ in range(idx):
            next(it)
        return next(it)

    def __iter__(self):
        return iter(self._modules.values())

    def __len__(self):
        return len(self._modules)


def _get_norm_layer(norm):
    if norm is None:
        return None
    if isinstance(norm, str):
        key = norm.lower()
        if key in ['bn', 'batch', 'batchnorm', 'batchnorm2d']:
            return nn.BatchNorm2d
        if key in ['in', 'instance', 'instancenorm', 'instancenorm2d']:
            return nn.InstanceNorm2d
        if key in ['none', 'null', 'no']:
            return None
    if isinstance(norm, type) and issubclass(norm, nn.Module):
        return norm
    return nn.BatchNorm2d


def _normalize_scale(scale):
    """
    将 args.scale 归一化为正整数。
    若传入 list/tuple，仅取第一个元素，避免 [2,2] 被误解为 4。
    """
    if isinstance(scale, (list, tuple)):
        if len(scale) == 0:
            raise ValueError('scale list/tuple is empty')
        s = scale[0]
    else:
        s = scale

    if isinstance(s, float) and float(s).is_integer():
        s = int(s)
    if not isinstance(s, int):
        raise ValueError(f'Unsupported scale type: {type(s)}')

    if s <= 0:
        raise ValueError(f'scale must be positive integer, got {s}')
    return s


def make_model(args):
    feature_scale = getattr(args, 'feature_scale', 1)
    raw_scale = getattr(args, 'scale', 2)
    scale = _normalize_scale(raw_scale)

    # 提示：你的数据为 nx2，推荐 scale=2；Upsampler 支持 2^n 或 3
    if scale not in [2, 3, 4, 8, 16]:
        print(f'[WARN] Unusual scale={scale}. Your dataset is x2; common.Upsampler supports 2^n or 3.')

    more_layers = getattr(args, 'more_layers', 0)
    concat_x = getattr(args, 'concat_x', False)
    upsample_model = getattr(args, 'upsample_model', 'deconv')  # 'deconv' | 'bilinear' | 'nearest'
    pad = getattr(args, 'pad', 'zero')  # 'zero' | 'reflection'
    norm = getattr(args, 'norm', 'bn')
    need_bias = getattr(args, 'need_bias', True)

    n_input_channels = getattr(args, 'n_colors', getattr(args, 'in_channels', 1))
    n_output_channels = getattr(args, 'n_out', getattr(args, 'out_channels', 1))

    norm_layer = _get_norm_layer(norm)

    return UNet(
        n_input_channels=n_input_channels,
        n_output_channels=n_output_channels,
        feature_scale=feature_scale,
        more_layers=more_layers,
        concat_x=concat_x,
        upsample_model=upsample_model,
        pad=pad,
        norm_layer=norm_layer,
        need_bias=need_bias,
        scale=scale
    )


class UNet(nn.Module):
    def __init__(self, n_input_channels=1, n_output_channels=1, feature_scale=1, more_layers=0,
                 concat_x=False, upsample_model='deconv', pad='zero', norm_layer=nn.BatchNorm2d,
                 need_bias=True, scale=2):

        super(UNet, self).__init__()

        self.feature_scale = feature_scale
        self.more_layers = more_layers
        self.concat_x = concat_x

        features = [64, 128, 256, 512, 1024]
        features = [max(1, x // self.feature_scale) for x in features]

        self.start = unetConv2d(
            n_input_channels,
            features[0] if not self.concat_x else max(1, features[0] - n_input_channels),
            norm_layer, need_bias, pad
        )

        self.down1 = unetDown(
            features[0],
            features[1] if not self.concat_x else max(1, features[1] - n_input_channels),
            norm_layer, need_bias, pad
        )
        self.down2 = unetDown(
            features[1],
            features[2] if not self.concat_x else max(1, features[2] - n_input_channels),
            norm_layer, need_bias, pad
        )
        self.down3 = unetDown(
            features[2],
            features[3] if not self.concat_x else max(1, features[3] - n_input_channels),
            norm_layer, need_bias, pad
        )
        self.down4 = unetDown(
            features[3],
            features[4] if not self.concat_x else max(1, features[4] - n_input_channels),
            norm_layer, need_bias, pad
        )

        if self.more_layers > 0:
            more_downs = [
                unetDown(
                    features[4],
                    features[4] if not self.concat_x else max(1, features[4] - n_input_channels),
                    norm_layer, need_bias, pad
                ) for _ in range(self.more_layers)
            ]
            more_ups = [
                unetUp(features[4], upsample_model, need_bias, pad, same_num_feat=True)
                for _ in range(self.more_layers)
            ]
            self.more_downs = ListModule(*more_downs)
            self.more_ups = ListModule(*more_ups)
        else:
            self.more_downs = None
            self.more_ups = None

        self.up4 = unetUp(features[3], upsample_model, need_bias, pad)
        self.up3 = unetUp(features[2], upsample_model, need_bias, pad)
        self.up2 = unetUp(features[1], upsample_model, need_bias, pad)
        self.up1 = unetUp(features[0], upsample_model, need_bias, pad)

        # 最终上采样到目标倍率（与你的数据一致：x2）
        self.upend = common.Upsampler(common.default_conv, scale, features[0], act=False)

        resblock = [
            common.ResBlock(
                common.default_conv, features[0], 3,
                act=nn.ReLU(True), bn=(norm_layer is not None), res_scale=1
            ) for _ in range(3)
        ]
        self.resblock = nn.Sequential(*resblock)

        self.final = conv(features[0], n_output_channels, 1, bias=need_bias, pad=pad)
        self.final = nn.Sequential(self.final, nn.Sigmoid())

        # 用于 concat_x 的金字塔
        self._pyramid_pool = nn.AvgPool2d(2, 2)

    def _build_downs_safely(self, x, target_levels):
        """
        为 concat_x 构建下采样金字塔，尺寸小于 2 时停止，避免 0 尺寸。
        """
        downs = [x]
        curr = x
        for _ in range(target_levels):
            h, w = curr.size(2), curr.size(3)
            if h < 2 or w < 2:
                break
            curr = self._pyramid_pool(curr)
            downs.append(curr)
        return downs

    def forward(self, inputs):
        target_levels = 4 + self.more_layers
        downs = self._build_downs_safely(inputs, target_levels)

        in64 = self.start(inputs)
        if self.concat_x and len(downs) >= 1:
            in64 = torch.cat([in64, downs[0]], 1)

        down1 = self.down1(down_inputs=in64, safe=True)
        if self.concat_x and len(downs) >= 2:
            down1 = torch.cat([down1, downs[1]], 1)

        down2 = self.down2(down_inputs=down1, safe=True)
        if self.concat_x and len(downs) >= 3:
            down2 = torch.cat([down2, downs[2]], 1)

        down3 = self.down3(down_inputs=down2, safe=True)
        if self.concat_x and len(downs) >= 4:
            down3 = torch.cat([down3, downs[3]], 1)

        down4 = self.down4(down_inputs=down3, safe=True)
        if self.concat_x and len(downs) >= 5:
            down4 = torch.cat([down4, downs[4]], 1)

        if self.more_layers > 0:
            prevs = [down4]
            for kk, d in enumerate(self.more_downs):
                out = d(down_inputs=prevs[-1], safe=True)
                if self.concat_x and len(downs) >= (kk + 6):
                    out = torch.cat([out, downs[kk + 5]], 1)
                prevs.append(out)

            up_ = self.more_ups[-1](prevs[-1], prevs[-2])
            for idx in range(self.more_layers - 1):
                l = self.more_ups[self.more_layers - idx - 2]
                up_ = l(up_, prevs[self.more_layers - idx - 2])
        else:
            up_ = down4

        up4 = self.up4(up_, down3)
        up3 = self.up3(up4, down2)
        up2 = self.up2(up3, down1)
        up1 = self.up1(up2, in64)
        output = self.upend(up1)  # 放大到最终尺度（×scale）
        output = self.resblock(output)
        return self.final(output)


class unetConv2d(nn.Module):
    def __init__(self, in_size, out_size, norm_layer, need_bias, pad):
        super(unetConv2d, self).__init__()
        if norm_layer is not None:
            self.conv1 = nn.Sequential(
                conv(in_size, out_size, 3, bias=need_bias, pad=pad),
                norm_layer(out_size),
                nn.ReLU(inplace=False)
            )
            self.conv2 = nn.Sequential(
                conv(out_size, out_size, 3, bias=need_bias, pad=pad),
                norm_layer(out_size),
                nn.ReLU(inplace=False)
            )
        else:
            self.conv1 = nn.Sequential(
                conv(in_size, out_size, 3, bias=need_bias, pad=pad),
                nn.ReLU(inplace=False)
            )
            self.conv2 = nn.Sequential(
                conv(out_size, out_size, 3, bias=need_bias, pad=pad),
                nn.ReLU(inplace=False)
            )

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs


class unetDown(nn.Module):
    def __init__(self, in_size, out_size, norm_layer, need_bias, pad):
        super(unetDown, self).__init__()
        self.conv = unetConv2d(in_size, out_size, norm_layer, need_bias, pad)
        self.down = nn.MaxPool2d(2, 2)

    def forward(self, down_inputs, safe=False):
        """
        safe=True 时，若空间尺寸不足以做 2x2 池化，则跳过池化，直接做卷积。
        """
        x = down_inputs
        if safe:
            h, w = x.size(2), x.size(3)
            if h < 2 or w < 2:
                return self.conv(x)
        x = self.down(x)
        x = self.conv(x)
        return x


class unetUp(nn.Module):
    def __init__(self, out_size, upsample_model, need_bias, pad, same_num_feat=False):
        super(unetUp, self).__init__()
        n_feat = out_size if same_num_feat else out_size * 2
        if upsample_model == 'deconv':
            self.up = nn.ConvTranspose2d(n_feat, out_size, 4, stride=2, padding=1)
            self.conv = unetConv2d(out_size * 2, out_size, None, need_bias, pad)
        elif upsample_model in ['bilinear', 'nearest']:
            self.up = nn.Sequential(
                nn.Upsample(
                    scale_factor=2,
                    mode=upsample_model,
                    align_corners=False if upsample_model == 'bilinear' else None
                ),
                conv(n_feat, out_size, 3, bias=need_bias, pad=pad)
            )
            self.conv = unetConv2d(out_size * 2, out_size, None, need_bias, pad)
        else:
            raise AssertionError("upsample_model must be 'deconv', 'bilinear', or 'nearest'")

    def _center_crop(self, x, target_h, target_w):
        h, w = x.size(2), x.size(3)
        if h == target_h and w == target_w:
            return x
        y1 = max(0, (h - target_h) // 2)
        x1 = max(0, (w - target_w) // 2)
        y2 = y1 + min(target_h, h)
        x2 = x1 + min(target_w, w)
        return x[:, :, y1:y2, x1:x2]

    def _pad_to(self, x, target_h, target_w):
        h, w = x.size(2), x.size(3)
        if h == target_h and w == target_w:
            return x
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        if pad_top or pad_bottom or pad_left or pad_right:
            x = nn.functional.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
        return x

    def forward(self, inputs1, inputs2):
        in1_up = self.up(inputs1)
        th, tw = in1_up.size(2), in1_up.size(3)

        h2, w2 = inputs2.size(2), inputs2.size(3)

        if h2 > th or w2 > tw:
            inputs2_ = self._center_crop(inputs2, min(th, h2), min(tw, w2))
        else:
            inputs2_ = inputs2

        inputs2_ = self._pad_to(inputs2_, th, tw)

        if inputs2_.size(2) != th or inputs2_.size(3) != tw:
            inputs2_ = self._center_crop(inputs2_, th, tw)

        output = self.conv(torch.cat([in1_up, inputs2_], 1))
        return output