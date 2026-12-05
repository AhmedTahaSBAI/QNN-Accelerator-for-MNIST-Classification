-- ============================================================
-- top.vhd
-- ============================================================
-- Compatibility wrapper.
--
-- The reusable accelerator IP is qnn_core. This wrapper keeps old
-- Vivado projects/testbenches that still reference entity "top" from
-- breaking while the project is being migrated.
-- ============================================================

library ieee;
use ieee.std_logic_1164.all;

entity top is
    port (
        clk         : in  std_logic;
        rst         : in  std_logic;
        start       : in  std_logic;

        image_addr  : out std_logic_vector(9 downto 0);
        image_pixel : in  std_logic_vector(7 downto 0);

        prediction  : out std_logic_vector(3 downto 0);
        done        : out std_logic
    );
end entity;

architecture rtl of top is
begin

    qnn_core_inst : entity work.qnn_core
        port map (
            clk         => clk,
            rst         => rst,
            start       => start,
            image_addr  => image_addr,
            image_pixel => image_pixel,
            prediction  => prediction,
            done        => done
        );

end architecture;
