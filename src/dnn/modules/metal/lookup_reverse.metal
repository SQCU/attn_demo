// The first occurrence of each sorted row owns all of its channels.
// Ties in the row number are broken by the original occurrence index.
// A later zero cotangent cannot change the order of earlier additions.
uint col = thread_position_in_grid.x;
uint j = thread_position_in_grid.y;
uint row = ids[order[j]];
if (j && row==ids[order[j-1]]) return;
float total = 0;
for (; j<uint(ids_shape[0]) && row==ids[order[j]]; ++j) {
    total += float(updates[order[j]*D+col]);
}
sums[row*D+col] = total;
