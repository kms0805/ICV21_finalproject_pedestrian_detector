function [samples, bboxes] = get_sliding_window_samples(test_img, stride, ...
    window_size, n_scale, reduce_ratio, ftype)
% GET_SLIDING_WINDOW_SAMPLES Extract features from multi-scale sliding windows.
%   ftype: 1 = HOG, 2 = LBP, 3 = raw image patches (cell array)

win_h = window_size(1);
win_w = window_size(2);

% Determine feature dimension from a dummy window
if ftype == 1
    feat_dim = numel(extractHOGFeatures(zeros(win_h, win_w, 'uint8')));
elseif ftype == 2
    feat_dim = numel(extractLBPFeatures(zeros(win_h, win_w, 'uint8'), 'CellSize', [6 12]));
end

if ftype == 3
    samples = {};
else
    samples = [];
end
bboxes = [];

test_img_i = test_img;
r = 1;

for s = 1:n_scale
    img_h = size(test_img_i, 1);
    img_w = size(test_img_i, 2);
    if img_h < win_h || img_w < win_w
        break
    end

    rend = img_h - win_h + 1;
    cend = img_w - win_w + 1;
    n_windows = ceil(rend / stride) * ceil(cend / stride);

    if ftype == 3
        samples_i = cell(n_windows, 1);
    else
        samples_i = zeros(n_windows, feat_dim);
    end
    bboxes_i = zeros(n_windows, 4);
    idx = 1;

    for ri = 1:stride:rend
        for ci = 1:stride:cend
            patch = test_img_i(ri:ri+win_h-1, ci:ci+win_w-1);
            bbox = [round(ci/r), round(ri/r), ...
                    round((ci+win_w-2)/r), round((ri+win_h-2)/r)];

            if ftype == 1
                samples_i(idx, :) = extractHOGFeatures(patch);
            elseif ftype == 2
                samples_i(idx, :) = extractLBPFeatures(patch, 'CellSize', [6 12]);
            else
                samples_i{idx} = patch;
            end
            bboxes_i(idx, :) = bbox;
            idx = idx + 1;
        end
    end

    samples = [samples; samples_i];
    bboxes = [bboxes; bboxes_i];
    r = r * reduce_ratio;
    test_img_i = imresize(test_img_i, reduce_ratio);
end
end
