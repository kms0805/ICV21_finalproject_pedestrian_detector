function write_gt_from_anno(anno_dir)
% WRITE_GT_FROM_ANNO Generate ground truth file (gt.txt) from annotation files.

delete('gt.txt');
files = dir(anno_dir);
files = files(3:end);

fid = fopen('gt.txt', 'w');
for i = 1:size(files, 1)
    record = info_from_anno(fullfile(anno_dir, files(i).name));
    for j = 1:length(record.objects)
        name = record.imgname;
        bbox = record.objects(j).bbox;
        fprintf(fid, '%s %d %d %d %d\n', name(10:end), bbox);
    end
end
fclose(fid);
end
