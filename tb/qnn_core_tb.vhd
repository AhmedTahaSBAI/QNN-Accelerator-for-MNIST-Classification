library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

use work.types_pkg.all;

entity qnn_core_tb is
end entity;

architecture sim of qnn_core_tb is

    constant CLK_PERIOD : time := 10 ns;
    constant TIMEOUT_CYCLES : natural := 5000;

    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    signal start : std_logic := '0';
    signal image_mem : pixel_vec_t := (others => (others => '0'));
    signal image_addr : std_logic_vector(9 downto 0) := (others => '0');
    signal image_pixel : std_logic_vector(7 downto 0) := (others => '0');
    signal prediction : std_logic_vector(3 downto 0);
    signal done : std_logic;

begin

    drive_image_pixel : process(clk, rst)
    begin
        if rst = '1' then
            image_pixel <= (others => '0');
        elsif rising_edge(clk) then
            if to_integer(unsigned(image_addr)) < image_mem'length then
                image_pixel <= std_logic_vector(
                    image_mem(to_integer(unsigned(image_addr)))
                );
            else
                image_pixel <= (others => '0');
            end if;
        end if;
    end process;

    dut : entity work.qnn_core
        port map(
            clk        => clk,
            rst        => rst,
            start      => start,
            image_addr  => image_addr,
            image_pixel => image_pixel,
            prediction => prediction,
            done       => done
        );

    clk <= not clk after CLK_PERIOD / 2;

    stimulus : process
        file image_file : text open read_mode is "test_image.mem";
        variable line_buffer : line;
        variable pixel_value : integer;
    begin
        for i in image_mem'range loop
            assert not endfile(image_file)
                report "test_image.mem has fewer than 784 pixel values"
                severity failure;

            readline(image_file, line_buffer);
            read(line_buffer, pixel_value);

            assert pixel_value >= 0 and pixel_value <= 255
                report "Pixel value out of unsigned 8-bit range in mem/test_image.mem"
                severity failure;

            image_mem(i) <= to_unsigned(pixel_value, 8);
        end loop;

        rst <= '1';
        start <= '0';
        wait for 5 * CLK_PERIOD;
        wait until rising_edge(clk);

        rst <= '0';
        wait until rising_edge(clk);

        start <= '1';
        wait until rising_edge(clk);
        start <= '0';

        for cycle in 0 to TIMEOUT_CYCLES - 1 loop
            wait until rising_edge(clk);

            if done = '1' then
                report "QNN inference completed. Prediction = "
                    & integer'image(to_integer(unsigned(prediction)))
                    severity note;

                wait for 2 * CLK_PERIOD;

                assert false
                    report "Simulation finished successfully"
                    severity failure;
            end if;
        end loop;

        assert false
            report "Timeout waiting for done"
            severity failure;
    end process;

end architecture;
