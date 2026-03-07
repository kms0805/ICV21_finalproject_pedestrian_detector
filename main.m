% Introduction to Computer Vision Assignment #4 (Final Project)
% < Sliding Window-based Object Detection >
% SNU ECE 2018-14643

clear;
clc;

%% Directory Settings
train_pos_dir = 'INRIAPerson/train_64x128_H96/pos/';
train_neg_dir = 'INRIAPerson/Train/neg/';
test_pos_dir  = 'INRIAPerson/Test/pos/';
test_anno_dir = 'INRIAPerson/Test/annotations/';

%% Load Training Data
win_h = 128;
win_w = 64;
[pos_list, npos] = getimglist_for_train(train_pos_dir, win_h, win_w, 1);
[neg_list, nneg] = getimglist_for_train(train_neg_dir, win_h, win_w, 0);

%% Detection Parameters
stride = 8;
window_size = [128 64];
n_scale = 10;
reduce_ratio = 0.8;
gt_file = 'gt.txt';
hog_cell = [8 8];
hog_block = [2 2];
lbp_cell = [6 12];

%% Generate Ground Truth
write_gt_from_anno(test_anno_dir);

%% =================== 1. HOG + SVM ===================
pos_hog = getHOGs(pos_list, hog_cell, hog_block);
neg_hog = getHOGs(neg_list, hog_cell, hog_block);
[w_hog, b_hog] = train_svm(pos_hog, neg_hog, npos, nneg);

tic
[bboxes, confs, img_ids] = detect(w_hog, b_hog, test_pos_dir, ...
    stride, window_size, n_scale, reduce_ratio, 1);
toc

[gt_ids, gt_bboxes, gt_isclaimed, tp, fp, dup] = ...
    evaluate_detections(bboxes, confs, img_ids, gt_file, 1);
visualize_detections_by_image(bboxes, confs, img_ids, tp, fp, test_pos_dir, gt_file);

%% =================== 2. Cascade ===================
blocks = getblocks_bbox();
cascade_clf = training_cascade_classifier(pos_list, neg_list, blocks, 0.01, 0.7, 0.9975);

tic
[bboxes, confs, img_ids] = detect_cascade(cascade_clf, test_pos_dir, ...
    stride, window_size, n_scale, reduce_ratio);
toc

[gt_ids, gt_bboxes, gt_isclaimed, tp, fp, dup] = ...
    evaluate_detections(bboxes, confs, img_ids, gt_file, 1);
visualize_detections_by_image(bboxes, confs, img_ids, tp, fp, test_pos_dir, gt_file);

%% =================== 3. LBP + SVM ===================
pos_lbp = getLBPs(pos_list, lbp_cell);
neg_lbp = getLBPs(neg_list, lbp_cell);
[w_lbp, b_lbp] = train_svm(pos_lbp, neg_lbp, npos, nneg);

tic
[bboxes, confs, img_ids] = detect(w_lbp, b_lbp, test_pos_dir, ...
    stride, window_size, n_scale, reduce_ratio, 2);
toc

[gt_ids, gt_bboxes, gt_isclaimed, tp, fp, dup] = ...
    evaluate_detections(bboxes, confs, img_ids, gt_file, 1);
visualize_detections_by_image(bboxes, confs, img_ids, tp, fp, test_pos_dir, gt_file);

%% =================== 4. HOG + LBP Hybrid ===================
[w_hog, b_hog] = train_svm(pos_hog, neg_hog, npos, nneg);
[w_lbp, b_lbp] = train_svm(pos_lbp, neg_lbp, npos, nneg);

tic
[bboxes, confs, img_ids] = detect_hybrid(w_hog, b_hog, w_lbp, b_lbp, ...
    test_pos_dir, stride, window_size, n_scale, reduce_ratio);
toc

[gt_ids, gt_bboxes, gt_isclaimed, tp, fp, dup] = ...
    evaluate_detections(bboxes, confs, img_ids, gt_file, 1);
visualize_detections_by_image(bboxes, confs, img_ids, tp, fp, test_pos_dir, gt_file);
