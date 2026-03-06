function [test_bboxes, test_confidences, test_image_ids] = detect(w, b, test_dir, ...
    stride, window_size, n_scale, reduce_ratio, ftype)
% DETECT Run sliding window detection with a single feature type.
%   ftype: 1 = HOG, 2 = LBP

test_bboxes = [];
test_confidences = [];
test_image_ids = cell(0, 1);

testfiles = dir(test_dir);
testfiles = testfiles(3:end);
n = size(testfiles, 1);

for i = 1:n
    if rem(i, 20) == 0
        fprintf('Processing %d/%d\n', i, n);
    end
    test_img = rgb2gray(imread(fullfile(test_dir, testfiles(i).name)));
    [samples, bboxes] = get_sliding_window_samples(test_img, stride, ...
        window_size, n_scale, reduce_ratio, ftype);
    confidences = samples * w + b;

    % Filter positive detections (vectorized)
    pos_mask = confidences > 0;
    cur_bboxes = bboxes(pos_mask, :);
    cur_confs = confidences(pos_mask);

    if ~isempty(cur_confs)
        is_max = nmss(cur_bboxes, cur_confs);
        cur_bboxes = cur_bboxes(is_max, :);
        cur_confs = cur_confs(is_max);
        n_det = size(cur_bboxes, 1);

        test_bboxes = [test_bboxes; cur_bboxes];
        test_confidences = [test_confidences; cur_confs];
        test_image_ids = [test_image_ids; repmat({testfiles(i).name}, n_det, 1)];
    end
end
end
