library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types_pkg.all;


-- ============================================================
-- ARGMAX
-- Finds index of maximum value among N inputs
-- Used for final digit classification
-- ============================================================

entity argmax is
    generic (
        N_OUTPUT : integer := 10
    );
    port (
        clk          : in  std_logic;
        rst          : in  std_logic;
        en_argmax    : in  std_logic;

        data_in      : in  out_vec_t;

        max_idx      : out integer range 0 to N_OUTPUT-1
          );
end entity;

architecture rtl of argmax is
    type stage1_arr is array(0 to 4) of signed(7 downto 0);
    type stage1_idx is array(0 to 4) of integer range 0 to 9;
    type stage2_arr is array(0 to 1) of signed(7 downto 0);
    type stage2_idx is array(0 to 1) of integer range 0 to 9;

    signal s1_val : stage1_arr;
    signal s1_idx : stage1_idx;
    signal s2_val : stage2_arr;
    signal s2_idx : stage2_idx;
    signal s3_val : signed(7 downto 0);
    signal s3_idx : integer range 0 to 9;

    signal valid1, valid2, valid3 : std_logic := '0';
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                valid1 <= '0'; valid2 <= '0'; valid3 <= '0';
            else
                -- Stage 1: 5 independent parallel comparisons
                if en_argmax = '1' then
                    for k in 0 to 4 loop
                        if data_in(2*k) > data_in(2*k+1) then
                            s1_val(k) <= data_in(2*k);
                            s1_idx(k) <= 2*k;
                        else
                            s1_val(k) <= data_in(2*k+1);
                            s1_idx(k) <= 2*k+1;
                        end if;
                    end loop;
                    valid1 <= '1';
                else
                    valid1 <= '0';
                end if;

                -- Stage 2: 2 independent comparisons on stage-1 results
                if valid1 = '1' then
                    if s1_val(0) > s1_val(1) then
                        s2_val(0) <= s1_val(0); s2_idx(0) <= s1_idx(0);
                    else
                        s2_val(0) <= s1_val(1); s2_idx(0) <= s1_idx(1);
                    end if;
                    if s1_val(2) > s1_val(3) then
                        s2_val(1) <= s1_val(2); s2_idx(1) <= s1_idx(2);
                    else
                        s2_val(1) <= s1_val(3); s2_idx(1) <= s1_idx(3);
                    end if;
                    -- carry the 9th (unpaired) element forward via s1_val(4)/s1_idx(4)
                    valid2 <= '1';
                else
                    valid2 <= '0';
                end if;

                -- Stage 3: final comparisons -> max_idx_reg
                if valid2 = '1' then
                    -- compare s2_val(0) vs s2_val(1), then winner vs s1_val(4)
                    if s2_val(0) > s2_val(1) then
                        s3_val <= s2_val(0); s3_idx <= s2_idx(0);
                    else
                        s3_val <= s2_val(1); s3_idx <= s2_idx(1);
                    end if;
                    -- (combine into max_idx_reg here)
                    valid3 <= '1';
                end if;
                if valid3 = '1' then
                    if s3_val > s1_val(4) then
                        max_idx<= s3_idx;
                    else
                        max_idx <= s1_idx(4);
                    end if;
                end if;
            end if;
        end if;
    end process;

end architecture;