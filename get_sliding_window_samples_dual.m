function [samples_hog, samples_lbp, bboxes] = get_sliding_window_samples_dual( ...
    test_img, stride, window_size, n_scale, reduce_ratio)
% GET_SLIDING_WINDOW_SAMPLES_DUAL Extract both HOG and LBP features simultaneously.
%   Returns shared bboxes since both feature types use the same windows.

win_h = window_size(1);
win_w = window_size(2);

% Determine feature dimensions from dummy windows
dummy = zeros(win_h, win_w, 'uint8');
hog_dim = numel(extractHOGFeatures(dummy));
lbp_dim = numel(extractLBPFeatures(dummy, 'CellSize', [6 12]));

samples_hog = [];
samples_lbp = [];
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

    hog_i = zeros(n_windows, hog_dim);
    lbp_i = zeros(n_windows, lbp_dim);
    bboxes_i = zeros(n_windows, 4);
    idx = 1;

    for ri = 1:stride:rend
        for ci = 1:stride:cend
            patch = test_img_i(ri:ri+win_h-1, ci:ci+win_w-1);
            sr = round(ri / r);
            sc = round(ci / r);
            bbox = [sc, sr, sc + round(win_w/r) - 1, sr + round(win_h/r) - 1];

            hog_i(idx, :) = extractHOGFeatures(patch);
            lbp_i(idx, :) = extractLBPFeatures(patch, 'CellSize', [6 12]);
            bboxes_i(idx, :) = bbox;
            idx = idx + 1;
        end
    end

    samples_hog = [samples_hog; hog_i];
    samples_lbp = [samples_lbp; lbp_i];
    bboxes = [bboxes; bboxes_i];
    r = r * reduce_ratio;
    test_img_i = imresize(test_img_i, reduce_ratio);
end
end
